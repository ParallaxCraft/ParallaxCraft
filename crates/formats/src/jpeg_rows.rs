//! A baseline JPEG coded from its rows in bounded memory (pxc-mj0z; plans/fv/formats.md §7.2
//! "Staged export": "one PNG or JPEG image has one encoder, which reads the raster product tiles
//! in row order and keeps only the rows and the coder state that it needs"; with per-image
//! optimised Huffman tables, "two passes over the rows").
//!
//! The bytes are those of `craft_jpeg::encode_baseline_low_memory` for 8-bit RGBA at 4:4:4 (the
//! encoder of [`crate::encode::encode_jpeg_rgba`]): its colour conversion, its AAN forward DCT
//! and rounding, its scaled Annex K quantisation tables, its restart bands (whole MCU rows, about
//! 64 bands, each a restart interval) and its optimal Huffman tables (T.81 Annex K.2). These
//! rules are craft-jpeg's (craft-libs, MIT OR Apache-2.0), written again here around a row
//! source; a row-source entry of craft-jpeg is the proposal for craft-libs (track E, plan §10)
//! that replaces this module once it lands.
//!
//! The two passes are a spill, not a second read of the raster:
//!
//! 1. **Symbols.** [`JpegRows`] takes the rows in order, codes each MCU row (8 pixel rows: colour
//!    conversion, DCT, quantisation, the symbols with their extra bits, the MCU rows of a block in
//!    parallel), counts the symbols of each table and writes them to a part, 4 bytes a symbol,
//!    with a mark at the end of each restart band.
//! 2. **Assembly.** [`JpegTables::head`] gives the headers with the tables made from the counts;
//!    [`JpegAssembly`] reads the part back in bounded blocks and writes the entropy-coded data,
//!    the restart markers and the end of the image.

use std::io::{self, Write};

use rayon::prelude::*;

/// T.81 Annex K.1 example quantisation tables (natural order).
const Q_LUMA: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17,
    22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78,
    87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const Q_CHROMA: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Zig-zag position → natural index.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7,
    14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39,
    46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The pixel rows of an MCU row (4:4:4: one 8 × 8 block of each component).
pub const MCU_ROWS: u32 = 8;
/// The bytes of one spilled symbol.
pub const SYMBOL_BYTES: u64 = 4;
/// The most symbols of one 8 × 8 block: the DC size and at most 63 AC symbols (a ZRL stands for 16
/// zeros, so it never adds to the count of the coefficients it skips).
const MAX_BLOCK_SYMBOLS: u64 = 64;
/// The spilled mark of the end of a restart band (a symbol never sets bit 31).
const BAND_END: u32 = 1 << 31;
/// The bytes of the entropy-coded data that the assembly gathers before it writes them.
const OUT_BUFFER: usize = 1 << 16;

/// The bound of the spill of an image of `width × height` pixels: every block at its most symbols,
/// and one mark a band.
pub fn spill_bound(width: u32, height: u32) -> u64 {
    let blocks = u64::from(width).div_ceil(8) * u64::from(height).div_ceil(8) * 3;
    (blocks * MAX_BLOCK_SYMBOLS + u64::from(height).div_ceil(8)) * SYMBOL_BYTES
}

/// The working memory of [`JpegRows::push`] for blocks of `rows` pixel rows of `width` pixels:
/// the coefficients of each MCU row (6 bytes a pixel), its symbols (at most 12 bytes a pixel) and
/// the colour planes of every MCU row of the block coded at the same time (12 bytes a pixel).
pub fn push_memory(width: u32, rows: u32) -> u64 {
    let w = u64::from(width).div_ceil(8) * 8;
    let r = u64::from(rows).div_ceil(8) * 8;
    w * r * 30
}

/// The quantisation table for `quality` (1 to 100) in the usual scaling of the Annex K tables.
fn scaled_quant(base: &[u16; 64], quality: u8) -> [u16; 64] {
    let q = u32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    base.map(|b| ((u32::from(b) * scale + 50) / 100).clamp(1, 255) as u16)
}

/// The AAN output scale factors: `s[0] = 1`, `s[k] = cos(kπ/16)·√2`.
fn aan_scale() -> [f32; 8] {
    std::array::from_fn(|k| {
        if k == 0 {
            1.0
        } else {
            ((k as f64 * std::f64::consts::PI / 16.0).cos() * std::f64::consts::SQRT_2) as f32
        }
    })
}

/// The quantisation reciprocals with the AAN scaling folded in.
fn recip_table(q: &[u16; 64]) -> [f32; 64] {
    let s = aan_scale();
    std::array::from_fn(|i| 1.0 / (f32::from(q[i]) * s[i / 8] * s[i % 8] * 8.0))
}

/// One 8-point forward DCT (Arai–Agui–Nakajima) on `d[o + k·stride]`.
#[inline(always)]
fn aan_1d(d: &mut [f32; 64], o: usize, stride: usize) {
    let g = |k: usize| o + k * stride;
    let (t0, t7) = (d[g(0)] + d[g(7)], d[g(0)] - d[g(7)]);
    let (t1, t6) = (d[g(1)] + d[g(6)], d[g(1)] - d[g(6)]);
    let (t2, t5) = (d[g(2)] + d[g(5)], d[g(2)] - d[g(5)]);
    let (t3, t4) = (d[g(3)] + d[g(4)], d[g(3)] - d[g(4)]);
    let (t10, t13, t11, t12) = (t0 + t3, t0 - t3, t1 + t2, t1 - t2);
    d[g(0)] = t10 + t11;
    d[g(4)] = t10 - t11;
    let z1 = (t12 + t13) * 0.707_106_77;
    d[g(2)] = t13 + z1;
    d[g(6)] = t13 - z1;
    let (t10, t11, t12) = (t4 + t5, t5 + t6, t6 + t7);
    let z5 = (t10 - t12) * 0.382_683_43;
    let z2 = 0.541_196_1 * t10 + z5;
    let z4 = 1.306_563 * t12 + z5;
    let z3 = t11 * 0.707_106_77;
    let (z11, z13) = (t7 + z3, t7 - z3);
    d[g(5)] = z13 + z2;
    d[g(3)] = z13 - z2;
    d[g(1)] = z11 + z4;
    d[g(7)] = z11 - z4;
}

/// `x.round() as i16`: half away from zero, saturating.
#[inline(always)]
fn round_i16(x: f32) -> i16 {
    let c = x.clamp(-65536.0, 65536.0);
    let t = c as i32;
    let f = c - t as f32;
    let r = t + i32::from(f >= 0.5) - i32::from(f <= -0.5);
    r.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// The forward DCT of a level-shifted 8 × 8 block, quantised.
#[inline]
fn fdct_quant(block: &[f32; 64], recip: &[f32; 64], out: &mut [i16; 64]) {
    let mut d = *block;
    for r in 0..8 {
        aan_1d(&mut d, r * 8, 1);
    }
    for c in 0..8 {
        aan_1d(&mut d, c, 8);
    }
    for i in 0..64 {
        out[i] = round_i16(d[i] * recip[i]);
    }
}

/// The size category of `v` and its extra bits.
#[inline]
fn magnitude(v: i32) -> (u32, u32) {
    let a = v.unsigned_abs();
    let size = 32 - a.leading_zeros();
    let bits = if v < 0 { (v - 1) as u32 } else { v as u32 };
    (size, bits & ((1u32 << size) - 1))
}

/// The symbols of one quantised block in coding order, as spilled symbols: bits 0–7 the symbol,
/// 8–9 its table (0 DC luma, 1 AC luma, 2 DC chroma, 3 AC chroma), 10–13 the count of extra bits,
/// 14–29 those bits.
fn block_symbols(
    q: &[i16; 64],
    pred: &mut i32,
    chroma: bool,
    out: &mut Vec<u32>,
    freq: &mut [[u64; 256]; 4],
) {
    let base = if chroma { 2 } else { 0 };
    let mut sym = |ac: bool, s: u32, bits: u32, n: u32| {
        let table = base + usize::from(ac);
        freq[table][(s & 0xFF) as usize] += 1;
        out.push((s & 0xFF) | (table as u32) << 8 | (n & 0xF) << 10 | (bits & 0xFFFF) << 14);
    };
    let d = i32::from(q[0]) - *pred;
    *pred = i32::from(q[0]);
    let (s, b) = magnitude(d);
    sym(false, s, b, s);
    let mut run = 0u32;
    for &zi in &ZIGZAG[1..] {
        let v = i32::from(q[zi]);
        if v == 0 {
            run += 1;
            continue;
        }
        while run >= 16 {
            sym(true, 0xF0, 0, 0);
            run -= 16;
        }
        let (s, b) = magnitude(v);
        sym(true, (run << 4) | s, b, s);
        run = 0;
    }
    if run > 0 {
        sym(true, 0x00, 0, 0);
    }
}

/// The code lengths (`BITS`) and symbols (`HUFFVAL`) of the optimal table for `freq`: at most 16
/// bits, never the all-ones code, a table that nothing used holding symbol 0 (T.81 Annex K.2,
/// figures K.1 to K.4, with craft-jpeg's order of equal counts: the larger symbol first).
fn optimal_table(freq: &[u64; 256]) -> ([u8; 16], Vec<u8>) {
    let mut f = [0u64; 257];
    f[..256].copy_from_slice(freq);
    if f[..256].iter().all(|&c| c == 0) {
        f[0] = 1;
    }
    f[256] = 1;
    let mut size = [0usize; 257];
    let mut next: [Option<usize>; 257] = [None; 257];
    loop {
        let mut c1: Option<usize> = None;
        for i in 0..257 {
            if f[i] > 0 && c1.is_none_or(|c| f[i] <= f[c]) {
                c1 = Some(i);
            }
        }
        let Some(c1) = c1 else { break };
        let mut c2: Option<usize> = None;
        for i in 0..257 {
            if i != c1 && f[i] > 0 && c2.is_none_or(|c| f[i] <= f[c]) {
                c2 = Some(i);
            }
        }
        let Some(c2) = c2 else { break };
        f[c1] = f[c1].saturating_add(f[c2]);
        f[c2] = 0;
        let mut k = c1;
        size[k] += 1;
        while let Some(n) = next[k] {
            k = n;
            size[k] += 1;
        }
        next[k] = Some(c2);
        let mut k = c2;
        size[k] += 1;
        while let Some(n) = next[k] {
            k = n;
            size[k] += 1;
        }
    }
    let mut bits = [0usize; 257];
    for &s in &size {
        if s > 0 {
            bits[s.min(256)] += 1;
        }
    }
    for i in (17..257).rev() {
        while bits[i] >= 2 {
            let Some(j) = (1..i - 1).rev().find(|&j| bits[j] > 0) else { break };
            bits[i] -= 2;
            bits[i - 1] += 1;
            bits[j + 1] += 2;
            bits[j] -= 1;
        }
    }
    if let Some(i) = (1..=16).rev().find(|&i| bits[i] > 0) {
        bits[i] -= 1;
    }
    let mut vals = Vec::new();
    for len in 1..257 {
        vals.extend((0..256).filter(|&s| size[s] == len).map(|s| s as u8));
    }
    let mut out = [0u8; 16];
    for (o, &b) in out.iter_mut().zip(&bits[1..=16]) {
        *o = b.min(255) as u8;
    }
    (out, vals)
}

/// The canonical codes of a table (T.81 Annex C): symbol → (code, length).
fn codes(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut code = [(0u16, 0u8); 256];
    let (mut c, mut k) = (0u16, 0usize);
    for (len, &n) in bits.iter().enumerate() {
        for _ in 0..n {
            if let Some(&v) = vals.get(k) {
                code[v as usize] = (c, len as u8 + 1);
            }
            c = c.wrapping_add(1);
            k += 1;
        }
        c = c.wrapping_shl(1);
    }
    code
}

/// The geometry of the coding: the MCU grid and the restart bands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    width: usize,
    height: usize,
    /// MCUs across and down.
    mx: usize,
    my: usize,
    /// MCU rows of a restart band, and the bands.
    rows_per_band: usize,
    bands: usize,
}

impl Layout {
    fn new(width: u32, height: u32) -> io::Result<Self> {
        if width == 0 || height == 0 || width > 65_535 || height > 65_535 {
            return Err(io::Error::other(format!("a JPEG of {width} × {height} pixels")));
        }
        let (width, height) = (width as usize, height as usize);
        let (mx, my) = (width.div_ceil(8), height.div_ceil(8));
        // Whole MCU rows a band, at most 65,535 MCUs, about 64 bands (craft-jpeg's rule).
        let rows_per_band = (my / 64).clamp(1, (65_535 / mx).max(1));
        Ok(Layout { width, height, mx, my, rows_per_band, bands: my.div_ceil(rows_per_band) })
    }
}

/// The symbols of one MCU row with their counts.
struct RowSymbols {
    symbols: Vec<u32>,
    freq: Box<[[u64; 256]; 4]>,
}

/// Step 1: the rows of an RGBA image in order, coded into spilled symbols and counted. Give it
/// the rows in blocks of whole MCU rows with [`JpegRows::push`], then [`JpegRows::finish`].
pub struct JpegRows<W: Write> {
    out: W,
    layout: Layout,
    ql: [u16; 64],
    qc: [u16; 64],
    rl: [f32; 64],
    rc: [f32; 64],
    freq: Box<[[u64; 256]; 4]>,
    /// The next MCU row, and the DC values of the last blocks of the MCU row before it.
    mcu_y: usize,
    pred: [i32; 3],
    spilled: u64,
}

impl<W: Write> std::fmt::Debug for JpegRows<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JpegRows")
            .field("mcu_y", &self.mcu_y)
            .field("spilled", &self.spilled)
            .finish_non_exhaustive()
    }
}

impl<W: Write> JpegRows<W> {
    /// The coder of an image of `width × height` pixels at `quality` (1 to 100), spilling to `out`.
    pub fn new(out: W, width: u32, height: u32, quality: u8) -> io::Result<Self> {
        let layout = Layout::new(width, height)?;
        let (ql, qc) = (scaled_quant(&Q_LUMA, quality), scaled_quant(&Q_CHROMA, quality));
        Ok(JpegRows {
            out,
            layout,
            rl: recip_table(&ql),
            rc: recip_table(&qc),
            ql,
            qc,
            freq: Box::new([[0; 256]; 4]),
            mcu_y: 0,
            pred: [0; 3],
            spilled: 0,
        })
    }

    /// Codes the next rows: `rgba` holds whole MCU rows of `width` RGBA pixels (8 rows each; the
    /// last block of the image may end with a short one). The alpha is dropped.
    pub fn push(&mut self, rgba: &[u8]) -> io::Result<()> {
        let row = self.layout.width * 4;
        let rows = rgba.len() / row;
        let end = self.mcu_y * 8 + rows;
        if !rgba.len().is_multiple_of(row)
            || end > self.layout.height
            || (!rows.is_multiple_of(8) && end != self.layout.height)
        {
            return Err(io::Error::other("JPEG rows that are not whole MCU rows of the image"));
        }
        if rows > 0 {
            self.code(rgba)?;
        }
        Ok(())
    }

    /// Codes whole MCU rows (the last one may be short at the end of the image).
    fn code(&mut self, rgba: &[u8]) -> io::Result<()> {
        let l = self.layout;
        let row = l.width * 4;
        let (rl, rc) = (&self.rl, &self.rc);
        let first = self.mcu_y;
        let rows: Vec<&[u8]> = rgba.chunks(row * 8).collect();
        // The coefficients of each MCU row: per MCU, Y, Cb, Cr.
        let coefficients: Vec<Vec<[i16; 64]>> =
            rows.par_iter().map(|pixels| mcu_row_coefficients(pixels, l.width, rl, rc)).collect();
        let symbols: Vec<RowSymbols> = coefficients
            .par_iter()
            .enumerate()
            .map(|(i, coef)| {
                let mcu_y = first + i;
                let mut pred = if mcu_y.is_multiple_of(l.rows_per_band) {
                    [0; 3]
                } else if i == 0 {
                    self.pred
                } else {
                    last_dc(&coefficients[i - 1])
                };
                let mut out = Vec::with_capacity(coef.len() * 8);
                let mut freq = Box::new([[0u64; 256]; 4]);
                for (k, block) in coef.iter().enumerate() {
                    let c = k % 3;
                    block_symbols(block, &mut pred[c], c > 0, &mut out, &mut freq);
                }
                RowSymbols { symbols: out, freq }
            })
            .collect();
        let mut bytes = Vec::new();
        for (i, s) in symbols.into_iter().enumerate() {
            let mcu_y = first + i;
            for (t, f) in self.freq.iter_mut().zip(s.freq.iter()) {
                for (t, f) in t.iter_mut().zip(f) {
                    *t += f;
                }
            }
            bytes.clear();
            bytes.reserve(s.symbols.len() * 4 + 4);
            for v in &s.symbols {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            if (mcu_y + 1).is_multiple_of(l.rows_per_band) || mcu_y + 1 == l.my {
                bytes.extend_from_slice(&BAND_END.to_le_bytes());
            }
            self.out.write_all(&bytes)?;
            self.spilled += bytes.len() as u64;
        }
        if let Some(last) = coefficients.last() {
            self.pred = last_dc(last);
        }
        self.mcu_y += coefficients.len();
        Ok(())
    }

    /// The end of the rows: the spill and the tables.
    pub fn finish(self) -> io::Result<(W, JpegTables)> {
        if self.mcu_y != self.layout.my {
            return Err(io::Error::other(format!(
                "{} JPEG MCU rows are missing",
                self.layout.my - self.mcu_y
            )));
        }
        let tables = self.freq.each_ref().map(optimal_table);
        Ok((self.out, JpegTables { layout: self.layout, ql: self.ql, qc: self.qc, tables }))
    }
}

/// The DC values of the last blocks of an MCU row (Y, Cb, Cr).
fn last_dc(coef: &[[i16; 64]]) -> [i32; 3] {
    let n = coef.len();
    [i32::from(coef[n - 3][0]), i32::from(coef[n - 2][0]), i32::from(coef[n - 1][0])]
}

/// The quantised blocks of one MCU row of RGBA pixels (1 to 8 rows; a short row and the right
/// edge repeat the last pixel), per MCU: Y, Cb, Cr.
fn mcu_row_coefficients(rgba: &[u8], width: usize, rl: &[f32; 64], rc: &[f32; 64]) -> Vec<[i16; 64]> {
    let h = rgba.len() / (width * 4);
    // JFIF YCbCr, full range, level-shifted (craft-jpeg's conversion, in its order).
    let mut planes = [vec![0f32; h * width], vec![0f32; h * width], vec![0f32; h * width]];
    for (i, &[r, g, b, _]) in rgba.as_chunks::<4>().0.iter().enumerate() {
        let (r, g, b) = (f32::from(r), f32::from(g), f32::from(b));
        planes[0][i] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
        planes[1][i] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
        planes[2][i] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
    }
    let mx = width.div_ceil(8);
    let mut out = vec![[0i16; 64]; mx * 3];
    let mut blk = [0f32; 64];
    for bx in 0..mx {
        for (c, plane) in planes.iter().enumerate() {
            let x0 = bx * 8;
            if x0 + 8 <= width && h == 8 {
                for y in 0..8 {
                    let i = y * width + x0;
                    blk[y * 8..y * 8 + 8].copy_from_slice(&plane[i..i + 8]);
                }
            } else {
                for y in 0..8 {
                    let sy = y.min(h - 1);
                    let row = &plane[sy * width..(sy + 1) * width];
                    for x in 0..8 {
                        blk[y * 8 + x] = row[(x0 + x).min(width - 1)];
                    }
                }
            }
            fdct_quant(&blk, if c == 0 { rl } else { rc }, &mut out[bx * 3 + c]);
        }
    }
    out
}

/// What the assembly needs from the first step: the layout, the quantisation and the Huffman
/// tables (DC luma, AC luma, DC chroma, AC chroma).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegTables {
    layout: Layout,
    ql: [u16; 64],
    qc: [u16; 64],
    tables: [([u8; 16], Vec<u8>); 4],
}

/// A marker segment.
fn segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(payload);
}

impl JpegTables {
    /// The first bytes of the file: SOI, the JFIF APP0, the quantisation tables, the frame, the
    /// Huffman tables, the restart interval (more than one band) and the scan header.
    pub fn head(&self) -> Vec<u8> {
        let l = self.layout;
        let mut out = vec![0xFF, 0xD8];
        segment(&mut out, 0xE0, &[b'J', b'F', b'I', b'F', 0, 1, 2, 0, 0, 1, 0, 1, 0, 0]);
        for (id, q) in [(0u8, &self.ql), (1, &self.qc)] {
            let mut p = vec![id];
            p.extend(ZIGZAG.iter().map(|&i| q[i] as u8));
            segment(&mut out, 0xDB, &p);
        }
        let mut sof = vec![8];
        sof.extend_from_slice(&(l.height as u16).to_be_bytes());
        sof.extend_from_slice(&(l.width as u16).to_be_bytes());
        sof.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
        segment(&mut out, 0xC0, &sof);
        for ((bits, vals), class_id) in self.tables.iter().zip([0x00u8, 0x10, 0x01, 0x11]) {
            let mut p = vec![class_id];
            p.extend_from_slice(bits);
            p.extend_from_slice(vals);
            segment(&mut out, 0xC4, &p);
        }
        if l.bands > 1 {
            segment(&mut out, 0xDD, &((l.rows_per_band * l.mx) as u16).to_be_bytes());
        }
        segment(&mut out, 0xDA, &[3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);
        out
    }
}

/// Step 2: the entropy-coded data from the spill, given in blocks of any size with
/// [`JpegAssembly::push`] after [`JpegTables::head`], then [`JpegAssembly::finish`].
pub struct JpegAssembly<W: Write> {
    out: W,
    codes: [[(u16, u8); 256]; 4],
    bands: usize,
    band: usize,
    acc: u32,
    n: u32,
    buffer: Vec<u8>,
    /// The bytes of a symbol cut by the end of a block.
    partial: Vec<u8>,
}

impl<W: Write> std::fmt::Debug for JpegAssembly<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JpegAssembly").field("band", &self.band).finish_non_exhaustive()
    }
}

impl<W: Write> JpegAssembly<W> {
    pub fn new(out: W, tables: &JpegTables) -> Self {
        JpegAssembly {
            out,
            codes: tables.tables.each_ref().map(|(bits, vals)| codes(bits, vals)),
            bands: tables.layout.bands,
            band: 0,
            acc: 0,
            n: 0,
            buffer: Vec::with_capacity(OUT_BUFFER + 16),
            partial: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn put(&mut self, code: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.acc = (self.acc << len) | (code & ((1 << len) - 1));
        self.n += len;
        while self.n >= 8 {
            let b = (self.acc >> (self.n - 8)) as u8;
            self.buffer.push(b);
            if b == 0xFF {
                self.buffer.push(0);
            }
            self.n -= 8;
        }
        self.acc &= (1 << self.n) - 1;
    }

    fn symbol(&mut self, v: u32) -> io::Result<()> {
        if v == BAND_END {
            if self.n > 0 {
                let pad = 8 - self.n;
                self.put((1 << pad) - 1, pad);
            }
            if self.band + 1 < self.bands {
                self.buffer.extend_from_slice(&[0xFF, 0xD0 + (self.band % 8) as u8]);
            } else if self.band >= self.bands {
                return Err(io::Error::other("the JPEG spill has more bands than its image"));
            }
            self.band += 1;
        } else {
            let (s, table, n, bits) = (v & 0xFF, (v >> 8) & 3, (v >> 10) & 0xF, v >> 14);
            let (c, l) = self.codes[table as usize][s as usize];
            self.put(u32::from(c), u32::from(l));
            self.put(bits, n);
        }
        if self.buffer.len() >= OUT_BUFFER {
            self.out.write_all(&self.buffer)?;
            self.buffer.clear();
        }
        Ok(())
    }

    /// The next bytes of the spill.
    pub fn push(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        if !self.partial.is_empty() {
            let take = bytes.len().min(4 - self.partial.len());
            self.partial.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.partial.len() < 4 {
                return Ok(());
            }
            let v = u32::from_le_bytes([self.partial[0], self.partial[1], self.partial[2], self.partial[3]]);
            self.partial.clear();
            self.symbol(v)?;
        }
        let (words, rest) = bytes.as_chunks::<4>();
        for w in words {
            self.symbol(u32::from_le_bytes(*w))?;
        }
        self.partial.extend_from_slice(rest);
        Ok(())
    }

    /// The end of the spill: the last bytes and the end of the image.
    pub fn finish(mut self) -> io::Result<W> {
        if self.band != self.bands || !self.partial.is_empty() {
            return Err(io::Error::other("the JPEG spill ends before its image"));
        }
        self.buffer.extend_from_slice(&[0xFF, 0xD9]);
        self.out.write_all(&self.buffer)?;
        Ok(self.out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A spill cut at every point gives the same file: catches a lost or doubled symbol between
    /// the blocks that the store gives back.
    #[test]
    fn assembly_takes_the_spill_in_blocks_of_any_size() {
        let (w, h) = (21u32, 19u32);
        let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        let mut rows = JpegRows::new(Vec::new(), w, h, 75).unwrap();
        rows.push(&rgba).unwrap();
        let (spill, tables) = rows.finish().unwrap();
        let whole = {
            let mut a = JpegAssembly::new(tables.head(), &tables);
            a.push(&spill).unwrap();
            a.finish().unwrap()
        };
        for cut in [1usize, 3, 5, 7] {
            let mut a = JpegAssembly::new(tables.head(), &tables);
            spill.chunks(cut).try_for_each(|c| a.push(c)).unwrap();
            assert_eq!(a.finish().unwrap(), whole, "blocks of {cut} bytes");
        }
    }
}
