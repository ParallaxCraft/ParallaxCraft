//! The codecs of stored chunks (pxc-0j5a; plans/fv/platform.md §3.4 "One container format",
//! "Reader checks"; §3.10 rule 6, trial T-CODEC-0). `docs/artifact-format.md` is the normative
//! text.
//!
//! A chunk is stored as it is ([`Codec::None`]), or coded by LZ4 (the block format), optionally
//! after a lossless **record filter**. Every chunk is coded alone, so a reader of one tile or band
//! decodes only its chunk (the ranged reads of C6 and C8).
//!
//! **The record filter.** The writer describes its chunk as [`Segment`]s, each a run of records
//! of `lanes` values of `lane` bytes (an `f32` depth: 4 × 1; a position of three `f64`: 8 × 3; a
//! bit set or JSON: bytes, left as they are). A segment of numbers ([`Mode::PlanesDelta`]) puts
//! each byte of the record in a plane of its own (byte `k` of every record, then byte `k + 1`),
//! then takes in each plane the difference of each byte to the byte before it (wrapping). The
//! difference acts on the stored bits, never on floating-point values, so every bit comes back.
//! It starts again at each segment of each chunk. The filter is our own, with this fixed
//! definition (plans/fv/platform.md §3.10 rule 6); it is not the floating-point predictor of TIFF.
//!
//! **Measured** (pxc-0j5a, whole containers of the gopro-415 store, stored/unpacked bytes): depth
//! maps 0.71, C6's clean maps 0.66, cloud blocks 0.84, surfaces 0.66, surface candidates 0.44, C8's
//! parts 0.37 and fields 0.33 (with LZ4 alone: depth map tiles 0.85, clean maps 0.94, cloud blocks
//! 0.96, candidates 0.65). The planes without the difference were within 1 %, the difference of
//! each value before the planes larger. Zstandard in pure Rust (`ruzstd` 0.9, the only encoder
//! level it has) stored about as much as LZ4 with the filter, 20 to 40 times slower to encode and
//! 2 to 3 times slower to decode, so it is not used; the codes of Zstandard are reserved. Colours
//! are stored as bytes: their planes code larger.
//!
//! **Stored bytes of a filtered chunk:** the layout (`u32` segment count, then 16 bytes a segment:
//! `u64` length, `u8` lane bytes, `u8` lanes, `u8` mode, five zero bytes), then the LZ4 block of
//! the filtered stream, which is as long as the unpacked chunk. All numbers little-endian.
//!
//! **Reader checks.** A decoder never writes more than the unpacked length of the table entry, a
//! different length is an error, and it uses all the stored bytes; the layout is checked (count,
//! lengths that add up to the unpacked length, whole records, known lane sizes and modes, zero
//! bytes) before any byte of it is used. Every refusal is [`CodecError`], damage of the chunk.

use std::borrow::Cow;

/// The codec of a stored chunk: the `u16` of its table entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    /// The stored bytes are the unpacked bytes.
    None,
    /// LZ4 block format (`lz4_flex::block`).
    Lz4,
    /// The record filter, then LZ4.
    FilteredLz4,
}

impl Codec {
    /// The code in the table entry (2 and 4 are reserved for Zstandard, unfiltered and filtered).
    pub fn code(self) -> u16 {
        match self {
            Codec::None => 0,
            Codec::Lz4 => 1,
            Codec::FilteredLz4 => 3,
        }
    }

    /// The codec of a table code; `None` for a code this build does not know (an unsupported
    /// version, not damage).
    pub fn of_code(code: u16) -> Option<Self> {
        Some(match code {
            0 => Codec::None,
            1 => Codec::Lz4,
            3 => Codec::FilteredLz4,
            _ => return None,
        })
    }

    /// The bytes a read of a chunk with `stored` and `unpacked` lengths holds at once: the stored
    /// bytes, the unpacked output, and the buffer of the filter (plans/fv/platform.md §3.4
    /// "Reader checks": the budget counts all buffers live at the same time).
    pub fn read_bytes(self, stored: u64, unpacked: u64) -> u64 {
        match self {
            Codec::None => stored,
            Codec::Lz4 => stored.saturating_add(unpacked),
            Codec::FilteredLz4 => stored.saturating_add(unpacked.saturating_mul(2)),
        }
    }
}

/// The coder that a kind's chunks are stored with ([`coder_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Coder {
    /// Stored as they are.
    None,
    /// LZ4, with the record filter where the writer describes numbers.
    Lz4,
}

/// What the record filter does with a segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// The bytes as they are (bit sets, JSON, bytes with no structure).
    Copy,
    /// One plane for each byte of the record, then each byte of a plane less the byte before it
    /// (wrapping; the first stays).
    PlanesDelta,
}

impl Mode {
    fn code(self) -> u8 {
        match self {
            Mode::Copy => 0,
            Mode::PlanesDelta => 1,
        }
    }

    fn of_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Mode::Copy,
            1 => Mode::PlanesDelta,
            _ => return None,
        })
    }
}

/// One run of records of a chunk, for the record filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Segment {
    /// Bytes: a whole number of records.
    pub len: u64,
    /// The bytes of one value: 1, 2, 4 or 8.
    pub lane: u8,
    /// The values of one record: 1 to [`MAX_LANES`].
    pub lanes: u8,
    pub mode: Mode,
}

/// The most values of one record.
pub const MAX_LANES: u8 = 32;
/// The most segments of one chunk.
pub const MAX_SEGMENTS: u32 = 64;
const SEGMENT_BYTES: usize = 16;

impl Segment {
    /// `len` bytes with no structure, left as they are.
    pub fn bytes(len: usize) -> Self {
        Self { len: len as u64, lane: 1, lanes: 1, mode: Mode::Copy }
    }

    /// `len` bytes of records of `lanes` numbers of `lane` bytes each (floats, integers).
    pub fn numbers(len: usize, lane: u8, lanes: u8) -> Self {
        Self { len: len as u64, lane, lanes, mode: Mode::PlanesDelta }
    }

    fn record(&self) -> usize {
        usize::from(self.lane) * usize::from(self.lanes)
    }

    fn valid(&self) -> bool {
        matches!(self.lane, 1 | 2 | 4 | 8)
            && (1..=MAX_LANES).contains(&self.lanes)
            && self.len.is_multiple_of(self.record() as u64)
    }
}

/// A chunk that cannot be decoded: damage of that chunk.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a coded chunk cannot be decoded: {0}")]
pub struct CodecError(pub String);

fn bad(m: &str) -> CodecError {
    CodecError(m.to_string())
}

/// The coder of the chunks of a container kind: one table, measured (pxc-0j5a), not a setting. A
/// kind that is not here is stored as it is. The kind version of every task kind that writes a
/// container kind covers its coder (plans/fv/platform.md §3.4 "Checked ranged reads"): a change
/// here raises them.
pub fn coder_of(kind: &str) -> Coder {
    match kind {
        // The depth maps (C5), read many times by tile and band (C6, C8).
        "pxc.depth.map" | "pxc.depth.estimate" => Coder::Lz4,
        // C6: its clean maps, read by band; its records (JSON); the cloud.
        "c06.clean" | "c06.prepared" | "c06.fused" | "pxc.cloud.block" => Coder::Lz4,
        // C8 and C9: the artifacts between the tasks of the mesh step, and the surfaces.
        "c08.cubes" | "c08.field" | "c08.part" | "c08.reduced" | "c08.refused" => Coder::Lz4,
        "pxc.surface" | "pxc.surface.candidates" | "pxc.surface.voxels" | "pxc.surface.colours" => Coder::Lz4,
        // C10: the sample positions that the colour tasks ask of the windows (records of f64), and
        // the parts of the surface that its tasks hold.
        "c10.requests" | "c10.parts" => Coder::Lz4,
        _ => Coder::None,
    }
}

/// Chunks shorter than this are stored as they are: their coded form is not smaller.
pub const MIN_CODED: usize = 64;
/// Chunks longer than this are stored as they are: the input limit of one LZ4 block, as
/// craft-libs keeps it (`craft-usd` compress). The largest chunk of gopro-415 holds 741 MiB.
pub const MAX_CODED: usize = 0x7e00_0000;

/// Codes `bytes` (described by `layout`; empty: bytes with no structure) with `coder`. `None`
/// when the chunk is stored as it is: no coder, a chunk shorter than [`MIN_CODED`] or longer than
/// [`MAX_CODED`], or coded bytes that are not shorter (so a stored chunk is never longer than its
/// bytes).
pub fn encode(coder: Coder, layout: &[Segment], bytes: &[u8]) -> Option<(Codec, Vec<u8>)> {
    if coder == Coder::None || !(MIN_CODED..=MAX_CODED).contains(&bytes.len()) {
        return None;
    }
    let (codec, out) = if layout.iter().any(|s| s.mode != Mode::Copy) {
        let stream = filter(layout, bytes)?;
        let mut head = Vec::with_capacity(4 + layout.len() * SEGMENT_BYTES);
        head.extend_from_slice(&(layout.len() as u32).to_le_bytes());
        for s in layout {
            head.extend_from_slice(&s.len.to_le_bytes());
            head.extend_from_slice(&[s.lane, s.lanes, s.mode.code(), 0, 0, 0, 0, 0]);
        }
        // The LZ4 block goes to its place after the layout: the coded bytes are held once.
        let mut out = vec![0u8; head.len() + lz4_flex::block::get_maximum_output_size(stream.len())];
        let (start, block) = out.split_at_mut(head.len());
        start.copy_from_slice(&head);
        let coded = lz4_flex::block::compress_into(&stream, block).ok()?;
        out.truncate(head.len() + coded);
        out.shrink_to_fit();
        (Codec::FilteredLz4, out)
    } else {
        (Codec::Lz4, lz4_flex::block::compress(bytes))
    };
    (out.len() < bytes.len()).then_some((codec, out))
}

/// Decodes the checked stored bytes of a chunk whose table entry has `codec` and `unpacked`
/// bytes. The stored bytes of [`Codec::None`] are given back as they are.
pub fn decode<'a>(codec: Codec, stored: Cow<'a, [u8]>, unpacked: u64) -> Result<Cow<'a, [u8]>, CodecError> {
    if codec == Codec::None {
        return if stored.len() as u64 == unpacked { Ok(stored) } else { Err(bad("the stored length")) };
    }
    let n = usize::try_from(unpacked).map_err(|_| bad("the unpacked length"))?;
    let (layout, stream) = {
        let (layout, coded) = match codec {
            Codec::FilteredLz4 => read_layout(&stored, unpacked)?,
            _ => (Vec::new(), &stored[..]),
        };
        let mut stream = vec![0u8; n];
        // The LZ4 block ends where its stored bytes end: all are used, and the output is never
        // written past `n`.
        let wrote =
            lz4_flex::block::decompress_into(coded, &mut stream).map_err(|e| CodecError(e.to_string()))?;
        if wrote != n {
            return Err(bad("the LZ4 bytes do not give the unpacked length"));
        }
        (layout, stream)
    };
    // Owned stored bytes are freed before the filter's second buffer is made.
    drop(stored);
    if layout.is_empty() { Ok(Cow::Owned(stream)) } else { Ok(Cow::Owned(unfilter(&layout, stream))) }
}

/// Checks the hash-checked stored bytes of a chunk as [`decode`] does, without its output: `Ok`
/// exactly when [`decode`] of the same bytes, codec and unpacked length is `Ok` (pxc-aroh). The
/// layout of a filtered chunk is checked in full; the unfilter needs no check, as it cannot fail
/// on a checked layout. The LZ4 block is walked sequence by sequence with the checks of the
/// decoder (`lz4_flex::block::decompress_into`, safe decoder) and no output buffer, so a whole
/// check of a container holds no unpacked bytes and is far faster than the decode.
pub fn check(codec: Codec, stored: &[u8], unpacked: u64) -> Result<(), CodecError> {
    if codec == Codec::None {
        return if stored.len() as u64 == unpacked { Ok(()) } else { Err(bad("the stored length")) };
    }
    let n = usize::try_from(unpacked).map_err(|_| bad("the unpacked length"))?;
    let coded = match codec {
        Codec::FilteredLz4 => read_layout(stored, unpacked)?.1,
        _ => stored,
    };
    if lz4_walk(coded, n)? != n {
        return Err(bad("the LZ4 bytes do not give the unpacked length"));
    }
    Ok(())
}

/// The length that the LZ4 block `input` decodes to in an output of `capacity` bytes, or the error
/// of the decoder, without writing the output. Every refusal of `lz4_flex`'s safe block decoder
/// (0.11) is here, in its order: a token, a length byte or an offset past the input, literals past
/// the input or the output, a zero offset, an offset before the start of the output, a match past
/// the output. Its fast loop only skips checks that cannot fail where it runs. A length is summed
/// in a `u32` with wrapping, as the decoder does in a release build.
fn lz4_walk(input: &[u8], capacity: usize) -> Result<usize, CodecError> {
    let cut = || bad("the LZ4 bytes are cut short");
    let length = |pos: &mut usize| -> Result<usize, CodecError> {
        let mut n = 0u32;
        loop {
            let b = *input.get(*pos).ok_or_else(cut)?;
            *pos += 1;
            n = n.wrapping_add(u32::from(b));
            if b != 0xFF {
                return Ok(n as usize);
            }
        }
    };
    let (mut pos, mut out) = (0usize, 0usize);
    loop {
        let token = *input.get(pos).ok_or_else(cut)?;
        pos += 1;
        let mut literals = usize::from(token >> 4);
        if literals != 0 {
            if literals == 15 {
                literals += length(&mut pos)?;
            }
            if literals > input.len() - pos {
                return Err(bad("LZ4 literals past the stored bytes"));
            }
            if literals > capacity - out {
                return Err(bad("LZ4 literals past the unpacked length"));
            }
            pos += literals;
            out += literals;
        }
        if pos >= input.len() {
            return Ok(out);
        }
        let offset = input.get(pos..pos + 2).ok_or_else(cut)?;
        let offset = usize::from(u16::from_le_bytes([offset[0], offset[1]]));
        pos += 2;
        if offset == 0 {
            return Err(bad("an LZ4 match offset of zero"));
        }
        let mut matched = MIN_MATCH + usize::from(token & 0xF);
        if matched == MIN_MATCH + 15 {
            matched += length(&mut pos)?;
        }
        if matched > capacity - out {
            return Err(bad("an LZ4 match past the unpacked length"));
        }
        if offset > out {
            return Err(bad("an LZ4 match before the start of the output"));
        }
        out += matched;
    }
}

/// The shortest LZ4 match.
const MIN_MATCH: usize = 4;

/// The checked layout of a filtered chunk and the coded bytes after it.
fn read_layout(stored: &[u8], unpacked: u64) -> Result<(Vec<Segment>, &[u8]), CodecError> {
    let count =
        stored.get(..4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| bad("layout"))?;
    if count == 0 || count > MAX_SEGMENTS {
        return Err(bad("the segment count"));
    }
    let end = 4 + count as usize * SEGMENT_BYTES;
    let table = stored.get(4..end).ok_or_else(|| bad("the layout is cut short"))?;
    let mut layout = Vec::with_capacity(count as usize);
    let mut total = 0u64;
    for s in table.as_chunks::<SEGMENT_BYTES>().0 {
        let len = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let mode = Mode::of_code(s[10]).ok_or_else(|| bad("an unknown filter mode"))?;
        if s[11..].iter().any(|b| *b != 0) {
            return Err(bad("layout bytes that are not zero"));
        }
        let seg = Segment { len, lane: s[8], lanes: s[9], mode };
        if !seg.valid() {
            return Err(bad("a segment is not whole records of a known lane size"));
        }
        total = total.checked_add(len).ok_or_else(|| bad("segment lengths"))?;
        layout.push(seg);
    }
    if total != unpacked {
        return Err(bad("the segments do not add up to the unpacked length"));
    }
    Ok((layout, &stored[end..]))
}

/// The filtered stream of `bytes` (as long as `bytes`); `None` for a layout that does not
/// describe the bytes (a writer's error: the chunk is then stored as it is).
fn filter(layout: &[Segment], bytes: &[u8]) -> Option<Vec<u8>> {
    if layout.len() > MAX_SEGMENTS as usize
        || layout.iter().any(|s| !s.valid())
        || layout.iter().map(|s| s.len).sum::<u64>() != bytes.len() as u64
    {
        return None;
    }
    let mut out = vec![0u8; bytes.len()];
    let mut at = 0;
    for s in layout {
        let len = s.len as usize;
        let (src, dst) = (&bytes[at..at + len], &mut out[at..at + len]);
        match s.mode {
            Mode::Copy => dst.copy_from_slice(src),
            Mode::PlanesDelta => planes_delta(src, s.record(), dst),
        }
        at += len;
    }
    Some(out)
}

/// The unpacked bytes of a filtered stream with a checked layout.
fn unfilter(layout: &[Segment], stream: Vec<u8>) -> Vec<u8> {
    let mut out = vec![0u8; stream.len()];
    let mut at = 0;
    for s in layout {
        let len = s.len as usize;
        let (src, dst) = (&stream[at..at + len], &mut out[at..at + len]);
        match s.mode {
            Mode::Copy => dst.copy_from_slice(src),
            Mode::PlanesDelta => records_sum(src, s.record(), dst),
        }
        at += len;
    }
    out
}

/// Records of `r` bytes to `r` planes, each byte less the byte before it in its plane:
/// `dst[p·m + i] = src[i·r + p] − src[(i − 1)·r + p]` (wrapping; 0 before the first record). One
/// pass, in blocks of records that stay in the cache.
fn planes_delta(src: &[u8], r: usize, dst: &mut [u8]) {
    match r {
        1 => planes_delta_of::<1>(src, dst),
        2 => planes_delta_of::<2>(src, dst),
        3 => planes_delta_of::<3>(src, dst),
        4 => planes_delta_of::<4>(src, dst),
        6 => planes_delta_of::<6>(src, dst),
        8 => planes_delta_of::<8>(src, dst),
        12 => planes_delta_of::<12>(src, dst),
        16 => planes_delta_of::<16>(src, dst),
        20 => planes_delta_of::<20>(src, dst),
        24 => planes_delta_of::<24>(src, dst),
        _ => {
            let m = src.len() / r;
            let mut prev = vec![0u8; r];
            for (i, rec) in src.chunks_exact(r).enumerate() {
                for (p, (b, last)) in rec.iter().zip(&mut prev).enumerate() {
                    dst[p * m + i] = b.wrapping_sub(*last);
                    *last = *b;
                }
            }
        }
    }
}

const BLOCK: usize = 4096;

fn planes_delta_of<const R: usize>(src: &[u8], dst: &mut [u8]) {
    let (recs, _) = src.as_chunks::<R>();
    let m = recs.len();
    let mut prev = [0u8; R];
    for (b, block) in recs.chunks(BLOCK).enumerate() {
        let i0 = b * BLOCK;
        for (p, last) in prev.iter_mut().enumerate() {
            let plane = &mut dst[p * m + i0..p * m + i0 + block.len()];
            for (o, rec) in plane.iter_mut().zip(block) {
                *o = rec[p].wrapping_sub(*last);
                *last = rec[p];
            }
        }
    }
}

/// The inverse of [`planes_delta`].
fn records_sum(src: &[u8], r: usize, dst: &mut [u8]) {
    match r {
        1 => records_sum_of::<1>(src, dst),
        2 => records_sum_of::<2>(src, dst),
        3 => records_sum_of::<3>(src, dst),
        4 => records_sum_of::<4>(src, dst),
        6 => records_sum_of::<6>(src, dst),
        8 => records_sum_of::<8>(src, dst),
        12 => records_sum_of::<12>(src, dst),
        16 => records_sum_of::<16>(src, dst),
        20 => records_sum_of::<20>(src, dst),
        24 => records_sum_of::<24>(src, dst),
        _ => {
            let m = src.len() / r;
            let mut acc = vec![0u8; r];
            for (i, rec) in dst.chunks_exact_mut(r).enumerate() {
                for (p, (b, sum)) in rec.iter_mut().zip(&mut acc).enumerate() {
                    *sum = sum.wrapping_add(src[p * m + i]);
                    *b = *sum;
                }
            }
        }
    }
}

fn records_sum_of<const R: usize>(src: &[u8], dst: &mut [u8]) {
    let (recs, _) = dst.as_chunks_mut::<R>();
    let m = recs.len();
    let mut acc = [0u8; R];
    for (b, block) in recs.chunks_mut(BLOCK).enumerate() {
        let i0 = b * BLOCK;
        for (p, sum) in acc.iter_mut().enumerate() {
            let plane = &src[p * m + i0..p * m + i0 + block.len()];
            for (rec, v) in block.iter_mut().zip(plane) {
                *sum = sum.wrapping_add(*v);
                rec[p] = *sum;
            }
        }
    }
}
