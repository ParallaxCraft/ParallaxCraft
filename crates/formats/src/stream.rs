//! Raster files written in bounded memory (pxc-xbq1; plans/fv/formats.md §7.2 "Staged export":
//! "one PNG or JPEG image has one encoder, which reads the raster product tiles in row order and
//! keeps only the rows and the coder state that it needs"; the tiles of one TIFF are written by an
//! assembly "from the checked parts in a stable order, reading them in bounded blocks").
//!
//! Each file is made in two steps, because its first bytes name a length or an offset that only
//! the whole encoding gives (the PNG `IDAT` length, the TIFF directory offset):
//!
//! 1. **Parts.** The rows go through the coder into a part, a byte sink of any size (the store's
//!    streaming put): [`PngRows`] writes the zlib stream of the image, [`TiffChunks`] the
//!    compressed tiles or strips with their padding.
//! 2. **Assembly.** The head ([`png_head`], [`TiffChunks::head`]), the part read back in bounded
//!    blocks ([`PngAssembly`] frames it as `IDAT` chunks), and the tail ([`TiffChunks::tail`]).
//!
//! The bytes are those of the whole-image encoders ([`crate::encode::encode_png_rgba`],
//! [`crate::encode::encode_mask_png`], [`crate::encode::encode_tiff_rgba`]), so a raster that fits
//! in memory keeps its file. A PNG keeps the encoder's rules: the adaptive filter of each row
//! (the least sum of the filtered bytes as signed values, of Up, Sub, Average and Paeth in this
//! order, the later on a tie, a zero sum at once), the fast deflate coder fed one filtered row at
//! a time, and the stored form when the coder's output would be larger than it.

use std::io::{self, Write};

use craft_tiff::writer::encode as encode_value;
use craft_tiff::{ByteOrder, Value, tags};

/// The PNG signature.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// The longest `IDAT` chunk that the PNG encoder writes.
const MAX_IDAT: u64 = (u32::MAX >> 1) as u64;
/// The bytes of a stored deflate block.
const STORED_BLOCK: u64 = u16::MAX as u64;

/// The samples of a PNG pixel: 8-bit RGBA (the image) or 8-bit grey (the mask).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PngColour {
    Rgba,
    Grey,
}

impl PngColour {
    fn bytes(self) -> usize {
        match self {
            PngColour::Rgba => 4,
            PngColour::Grey => 1,
        }
    }

    fn colour_type(self) -> u8 {
        match self {
            PngColour::Rgba => 6,
            PngColour::Grey => 0,
        }
    }
}

/// A PNG chunk: length, type, data, CRC of the type and the data.
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc = crc32fast::Hasher::new();
    crc.update(kind);
    crc.update(data);
    out.extend_from_slice(&crc.finalize().to_be_bytes());
}

/// The first bytes of a PNG: the signature and the `IHDR` chunk.
pub fn png_head(width: u32, height: u32, colour: PngColour) -> Vec<u8> {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, colour.colour_type(), 0, 0, 0]);
    let mut out = PNG_SIGNATURE.to_vec();
    chunk(&mut out, b"IHDR", &ihdr);
    out
}

/// The Paeth predictor (ISO/IEC 15948 §9.4).
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i16::from(a) + i16::from(b) - i16::from(c);
    let (pa, pb, pc) = ((p - i16::from(a)).abs(), (p - i16::from(b)).abs(), (p - i16::from(c)).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// The row filters of PNG (ISO/IEC 15948 §9.2), by their type byte (1 Sub, 2 Up, 3 Average,
/// 4 Paeth); the left and upper-left neighbours of the first pixel are 0.
fn filter_row(kind: u8, bpp: usize, previous: &[u8], current: &[u8], out: &mut [u8]) {
    let (head, rest) = out.split_at_mut(bpp.min(out.len()));
    for (i, o) in head.iter_mut().enumerate() {
        *o = match kind {
            1 => current[i],
            2 | 4 => current[i].wrapping_sub(previous[i]),
            _ => current[i].wrapping_sub(previous[i] / 2),
        };
    }
    let cur = current.iter().skip(bpp);
    let left = current.iter();
    let up = previous.iter().skip(bpp);
    let up_left = previous.iter();
    match kind {
        1 => rest.iter_mut().zip(cur.zip(left)).for_each(|(o, (x, a))| *o = x.wrapping_sub(*a)),
        2 => rest.iter_mut().zip(cur.zip(up)).for_each(|(o, (x, b))| *o = x.wrapping_sub(*b)),
        3 => rest
            .iter_mut()
            .zip(cur.zip(left).zip(up))
            .for_each(|(o, ((x, a), b))| *o = x.wrapping_sub(((u16::from(*a) + u16::from(*b)) / 2) as u8)),
        _ => rest
            .iter_mut()
            .zip(cur.zip(left).zip(up).zip(up_left))
            .for_each(|(o, (((x, a), b), c))| *o = x.wrapping_sub(paeth(*a, *b, *c))),
    }
}

/// The cost of a filtered row for the adaptive choice: the sum of its bytes as signed values.
fn row_cost(row: &[u8]) -> u64 {
    row.iter().map(|&b| u64::from((b as i8).unsigned_abs())).sum()
}

/// The zlib stream of a PNG image, coded one row at a time into a part (step 1). Give it the
/// rows in order, then [`PngRows::finish`]. When [`PngRun::stored`] says so, the encoder writes the
/// stored form instead: code the rows again with [`PngRows::stored`].
pub struct PngRows<W: Write> {
    coder: Coder<W>,
    bpp: usize,
    row: usize,
    rows_left: u32,
    previous: Vec<u8>,
    /// The filter type byte and the filtered row.
    current: Vec<u8>,
    trial: Vec<u8>,
    raw: u64,
}

impl<W: Write> std::fmt::Debug for PngRows<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PngRows")
            .field("row", &self.row)
            .field("rows_left", &self.rows_left)
            .finish_non_exhaustive()
    }
}

enum Coder<W: Write> {
    Fast(fdeflate::Compressor<Counted<W>>),
    Stored(Stored<Counted<W>>),
}

/// What a coded PNG image gives its assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PngRun {
    /// The bytes of the zlib stream (the `IDAT` data).
    pub zlib: u64,
    /// The fast coder's output is larger than the stored form: the encoder writes the stored form.
    pub stored: bool,
}

impl<W: Write> PngRows<W> {
    /// The coder of an image of `width` × `height` pixels with the fast coder.
    pub fn new(out: W, width: u32, height: u32, colour: PngColour) -> io::Result<Self> {
        let coder = Coder::Fast(fdeflate::Compressor::new(Counted { inner: out, bytes: 0 })?);
        Ok(Self::with(coder, width, height, colour))
    }

    /// The coder of the stored form (rows with filter type 0).
    pub fn stored(out: W, width: u32, height: u32, colour: PngColour) -> io::Result<Self> {
        let row = width as usize * colour.bytes();
        let raw = (row as u64 + 1) * u64::from(height);
        let coder = Coder::Stored(Stored::new(Counted { inner: out, bytes: 0 }, raw)?);
        Ok(Self::with(coder, width, height, colour))
    }

    fn with(coder: Coder<W>, width: u32, height: u32, colour: PngColour) -> Self {
        let row = width as usize * colour.bytes();
        Self {
            coder,
            bpp: colour.bytes(),
            row,
            rows_left: height,
            previous: vec![0; row],
            current: vec![0; row + 1],
            trial: vec![0; row],
            raw: 0,
        }
    }

    /// Codes the next row (`width` pixels of the colour's samples).
    pub fn push(&mut self, row: &[u8]) -> io::Result<()> {
        if row.len() != self.row || self.rows_left == 0 {
            return Err(io::Error::other("a PNG row of the wrong length, or one row too many"));
        }
        self.rows_left -= 1;
        self.raw += self.row as u64 + 1;
        match &mut self.coder {
            Coder::Stored(s) => {
                s.write(&[0])?;
                s.write(row)
            }
            Coder::Fast(fast) => {
                let (mut best, mut best_cost) = (0u8, u64::MAX);
                for kind in [2u8, 1, 3, 4] {
                    filter_row(kind, self.bpp, &self.previous, row, &mut self.trial);
                    let cost = row_cost(&self.trial);
                    if cost <= best_cost {
                        best_cost = cost;
                        best = kind;
                        self.current[1..].copy_from_slice(&self.trial);
                        if cost == 0 {
                            break;
                        }
                    }
                }
                self.current[0] = best;
                fast.write_data(&self.current)?;
                self.previous.copy_from_slice(row);
                Ok(())
            }
        }
    }

    /// The end of the image: the part and what its assembly needs.
    pub fn finish(self) -> io::Result<(W, PngRun)> {
        if self.rows_left != 0 {
            return Err(io::Error::other(format!("{} PNG rows are missing", self.rows_left)));
        }
        let raw = usize::try_from(self.raw).map_err(io::Error::other)?;
        let stored_size = fdeflate::StoredOnlyCompressor::<()>::compressed_size(raw) as u64;
        match self.coder {
            Coder::Fast(fast) => {
                let out = fast.finish()?;
                Ok((out.inner, PngRun { zlib: out.bytes, stored: out.bytes > stored_size }))
            }
            Coder::Stored(s) => {
                let out = s.finish()?;
                Ok((out.inner, PngRun { zlib: out.bytes, stored: true }))
            }
        }
    }
}

/// A writer that counts its bytes.
struct Counted<W> {
    inner: W,
    bytes: u64,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// The stored zlib form of `raw` bytes, written in order with no seek: the zlib header, blocks
/// of 65,535 bytes each after its 5-byte header (the last one marked final), the Adler-32.
struct Stored<W> {
    out: W,
    raw: u64,
    seen: u64,
    adler: (u32, u32),
}

impl<W: Write> Stored<W> {
    fn new(mut out: W, raw: u64) -> io::Result<Self> {
        out.write_all(&[0x78, 0x01])?;
        Ok(Self { out, raw, seen: 0, adler: (1, 0) })
    }

    fn block_header(&mut self) -> io::Result<()> {
        let size = (self.raw - self.seen).min(STORED_BLOCK) as u16;
        let last = self.seen + STORED_BLOCK >= self.raw;
        self.out.write_all(&[u8::from(last), size as u8, (size >> 8) as u8, !size as u8, (!size >> 8) as u8])
    }

    fn write(&mut self, mut data: &[u8]) -> io::Result<()> {
        if self.seen + data.len() as u64 > self.raw {
            return Err(io::Error::other("more stored bytes than planned"));
        }
        for &b in data {
            self.adler.0 = (self.adler.0 + u32::from(b)) % 65_521;
            self.adler.1 = (self.adler.1 + self.adler.0) % 65_521;
        }
        while !data.is_empty() {
            if self.seen.is_multiple_of(STORED_BLOCK) {
                self.block_header()?;
            }
            let room = (STORED_BLOCK - self.seen % STORED_BLOCK) as usize;
            let (now, rest) = data.split_at(data.len().min(room));
            self.out.write_all(now)?;
            self.seen += now.len() as u64;
            data = rest;
        }
        Ok(())
    }

    fn finish(mut self) -> io::Result<W> {
        if self.seen != self.raw {
            return Err(io::Error::other("fewer stored bytes than planned"));
        }
        if self.raw == 0 {
            self.block_header()?;
        }
        let adler = (self.adler.1 << 16) | self.adler.0;
        self.out.write_all(&adler.to_be_bytes())?;
        Ok(self.out)
    }
}

/// The assembly of a PNG (step 2): after [`png_head`], the zlib stream of its part, given in
/// parts of any size, framed as `IDAT` chunks of the encoder's size, then `IEND`.
pub struct PngAssembly<W: Write> {
    out: W,
    left: u64,
    in_chunk: u64,
    crc: crc32fast::Hasher,
}

impl<W: Write> std::fmt::Debug for PngAssembly<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PngAssembly").field("left", &self.left).finish_non_exhaustive()
    }
}

impl<W: Write> PngAssembly<W> {
    /// The assembly of a zlib stream of `zlib` bytes ([`PngRun::zlib`]).
    pub fn new(out: W, zlib: u64) -> Self {
        Self { out, left: zlib, in_chunk: 0, crc: crc32fast::Hasher::new() }
    }

    /// The next bytes of the zlib stream.
    pub fn push(&mut self, mut data: &[u8]) -> io::Result<()> {
        if data.len() as u64 > self.left {
            return Err(io::Error::other("more PNG data than its length"));
        }
        while !data.is_empty() {
            if self.in_chunk == 0 {
                let len = self.left.min(MAX_IDAT);
                self.out.write_all(&(len as u32).to_be_bytes())?;
                self.out.write_all(b"IDAT")?;
                self.crc = crc32fast::Hasher::new();
                self.crc.update(b"IDAT");
                self.in_chunk = len;
            }
            let n = data.len().min(self.in_chunk as usize);
            let (now, rest) = data.split_at(n);
            self.out.write_all(now)?;
            self.crc.update(now);
            (self.in_chunk, self.left) = (self.in_chunk - n as u64, self.left - n as u64);
            if self.in_chunk == 0 {
                let crc = std::mem::replace(&mut self.crc, crc32fast::Hasher::new());
                self.out.write_all(&crc.finalize().to_be_bytes())?;
            }
            data = rest;
        }
        Ok(())
    }

    /// The end of the file: the `IEND` chunk.
    pub fn finish(mut self) -> io::Result<W> {
        if self.left != 0 {
            return Err(io::Error::other(format!("{} bytes of PNG data are missing", self.left)));
        }
        let mut end = Vec::with_capacity(12);
        chunk(&mut end, b"IEND", &[]);
        self.out.write_all(&end)?;
        Ok(self.out)
    }
}

/// The chunks of a TIFF image written in order into a part (step 1), and the head and tail of
/// its file (step 2), laid out as the TIFF writer of [`crate::encode::encode_tiff_rgba`] does:
/// the header, each chunk at an even offset, the values that do not fit their entry (each at an
/// even offset), the directory at an even offset.
#[derive(Clone, Debug)]
pub struct TiffChunks {
    big: bool,
    /// The bytes of the part so far (the chunks and their padding).
    len: u64,
    offsets: Vec<u64>,
    counts: Vec<u64>,
}

impl TiffChunks {
    pub fn new(big: bool) -> Self {
        Self { big, len: 0, offsets: Vec::new(), counts: Vec::new() }
    }

    fn header_len(&self) -> u64 {
        if self.big { 16 } else { 8 }
    }

    /// Writes the next chunk (compressed as the directory says) into the part.
    pub fn push(&mut self, part: &mut impl Write, chunk: &[u8]) -> io::Result<()> {
        if (self.header_len() + self.len) % 2 == 1 {
            part.write_all(&[0])?;
            self.len += 1;
        }
        self.offsets.push(self.header_len() + self.len);
        self.counts.push(chunk.len() as u64);
        part.write_all(chunk)?;
        self.len += chunk.len() as u64;
        Ok(())
    }

    fn offset_value(&self, v: &[u64]) -> Result<Value, String> {
        if self.big {
            return Ok(Value::Long8(v.to_vec()));
        }
        let long =
            v.iter().map(|&x| u32::try_from(x).map_err(|_| "classic TIFF larger than 4 GiB".to_string()));
        Ok(Value::Long(long.collect::<Result<_, _>>()?))
    }

    /// The tail of the file: the out-of-line values and the directory of `entries` (the tags of
    /// the image) with the chunk tags (`tiled`: tile offsets and counts; else strip ones), and
    /// the offset of the directory, which the head names.
    pub fn tail(
        &self,
        entries: &std::collections::BTreeMap<u16, Value>,
        tiled: bool,
    ) -> Result<(Vec<u8>, u64), String> {
        let o = ByteOrder::Little;
        let mut entries = entries.clone();
        let (ot, ct) = if tiled {
            (tags::TILE_OFFSETS, tags::TILE_BYTE_COUNTS)
        } else {
            (tags::STRIP_OFFSETS, tags::STRIP_BYTE_COUNTS)
        };
        entries.insert(ot, self.offset_value(&self.offsets)?);
        entries.insert(ct, self.offset_value(&self.counts)?);
        let start = self.header_len() + self.len;
        let mut tail = Vec::new();
        let pos = |tail: &Vec<u8>| start + tail.len() as u64;
        let align = |tail: &mut Vec<u8>| {
            if pos(tail) % 2 == 1 {
                tail.push(0);
            }
        };
        let inline = if self.big { 8 } else { 4 };
        let mut encoded = Vec::with_capacity(entries.len());
        for (&tag, v) in &entries {
            let bytes = encode_value(o, v);
            let at = if bytes.len() > inline {
                align(&mut tail);
                let p = pos(&tail);
                tail.extend_from_slice(&bytes);
                Some(p)
            } else {
                None
            };
            encoded.push((tag, v, bytes, at));
        }
        align(&mut tail);
        let directory = pos(&tail);
        let too_large = || "classic TIFF larger than 4 GiB".to_string();
        if !self.big && directory > u64::from(u32::MAX) {
            return Err(too_large());
        }
        let n = encoded.len();
        if self.big {
            tail.extend_from_slice(&(n as u64).to_le_bytes());
        } else {
            tail.extend_from_slice(
                &u16::try_from(n).map_err(|_| "more than 65535 entries".to_string())?.to_le_bytes(),
            );
        }
        for (tag, v, bytes, at) in &encoded {
            tail.extend_from_slice(&tag.to_le_bytes());
            tail.extend_from_slice(&(v.field_type() as u16).to_le_bytes());
            if self.big {
                tail.extend_from_slice(&(v.count() as u64).to_le_bytes());
            } else {
                tail.extend_from_slice(
                    &u32::try_from(v.count()).map_err(|_| "value count".to_string())?.to_le_bytes(),
                );
            }
            match at {
                Some(p) if self.big => tail.extend_from_slice(&p.to_le_bytes()),
                Some(p) => tail.extend_from_slice(&u32::try_from(*p).map_err(|_| too_large())?.to_le_bytes()),
                None => {
                    tail.extend_from_slice(bytes);
                    tail.extend(std::iter::repeat_n(0u8, inline - bytes.len()));
                }
            }
        }
        tail.extend(std::iter::repeat_n(0u8, if self.big { 8 } else { 4 }));
        Ok((tail, directory))
    }

    /// The head of the file: the little-endian header that names the directory at `directory`.
    pub fn head(&self, directory: u64) -> Result<Vec<u8>, String> {
        let mut head = b"II".to_vec();
        if self.big {
            head.extend_from_slice(&43u16.to_le_bytes());
            head.extend_from_slice(&8u16.to_le_bytes());
            head.extend_from_slice(&0u16.to_le_bytes());
            head.extend_from_slice(&directory.to_le_bytes());
        } else {
            head.extend_from_slice(&42u16.to_le_bytes());
            let d = u32::try_from(directory).map_err(|_| "classic TIFF larger than 4 GiB".to_string())?;
            head.extend_from_slice(&d.to_le_bytes());
        }
        Ok(head)
    }
}
