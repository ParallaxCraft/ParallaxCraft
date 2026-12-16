//! The value blocks of a filtered map's tile (schema version 5, pxc-rdh1): patched frame of
//! reference (PFOR, Zukowski et al. 2006, "Super-scalar RAM-CPU cache compression"). Unsigned
//! values below `2^24` are stored in blocks of [`BLOCK`] (the last of a sequence shorter): three
//! bytes `w`, `e`, `h`; the low `w` bits of every value, packed; the `e` exceptions' indexes in
//! the block (one byte each, ascending); their bits above the low `w`, `h` bits each, packed. Bits
//! are packed from the lowest bit of each byte up, each packed run padded with zero bits to a
//! whole byte. The writer picks the `w` of the fewest bytes, so that a few large values (a depth
//! edge) do not widen the whole block.
//!
//! Prediction residuals of a depth map follow a two-sided geometric distribution: measured on the
//! 415 maps of `gopro-415` this stores a depth in as many bytes as a Rice code (0.932 against 0.928
//! bytes a sample on a sample of 8 maps) and is decoded with no chain from value to value: every
//! value is one load, shift and mask at a place known from its index. A Rice code's quotient ends
//! where its zero bits end, so each value waits for the one before, and the reads of a map took
//! twice as long as LZ4's.

/// The values of one block.
pub(super) const BLOCK: usize = 64;
/// The widest value, bits.
pub(super) const MAX_BITS: u32 = 24;
/// The most bytes of a block of [`BLOCK`] values: the header and every value at its full width.
pub(super) const MAX_BLOCK_BYTES: usize = 3 + BLOCK * MAX_BITS as usize / 8;

fn bits(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// Packs the low `w` bits of each of `values` into `out`, padded to a whole byte.
fn pack(values: impl Iterator<Item = u32>, w: u32, out: &mut Vec<u8>) {
    if w == 0 {
        return;
    }
    let (mut acc, mut n) = (0u64, 0u32);
    for v in values {
        acc |= u64::from(v & ((1 << w) - 1)) << n;
        n += w;
        while n >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            n -= 8;
        }
    }
    if n > 0 {
        out.push(acc as u8);
    }
}

/// Appends `values` (each below `2^MAX_BITS`) in blocks to `out`.
pub(super) fn put(values: &[u32], out: &mut Vec<u8>) {
    for block in values.chunks(BLOCK) {
        // The values of each width; then the bytes of each choice of w.
        let mut widths = [0usize; 33];
        for v in block {
            widths[bits(*v) as usize] += 1;
        }
        let wmax = widths.iter().rposition(|c| *c > 0).unwrap_or(0) as u32;
        debug_assert!(wmax <= MAX_BITS);
        let (mut e, mut best) = (0usize, (usize::MAX, 0u32));
        for w in (0..=wmax).rev() {
            let cost = (block.len() * w as usize).div_ceil(8) + e + (e * (wmax - w) as usize).div_ceil(8);
            if cost <= best.0 {
                best = (cost, w);
            }
            e += widths[w as usize];
        }
        let w = best.1;
        let exceptions: Vec<usize> = (0..block.len()).filter(|i| bits(block[*i]) > w).collect();
        let h = if exceptions.is_empty() { 0 } else { wmax - w };
        out.extend_from_slice(&[w as u8, exceptions.len() as u8, h as u8]);
        pack(block.iter().copied(), w, out);
        out.extend(exceptions.iter().map(|i| *i as u8));
        pack(exceptions.iter().map(|i| block[*i] >> w), h, out);
    }
}

/// A reader of value blocks.
pub(super) struct Blocks<'a> {
    bytes: &'a [u8],
    at: usize,
}

/// `w`-bit values packed at the start of `packed`, into `out`; `packed` holds them all. One
/// loop for each width, so that its shifts are constants.
fn unpack(packed: &[u8], w: u32, out: &mut [u32]) {
    macro_rules! widths {
        ($($w:literal)*) => {
            match w {
                $($w => unpack_w::<$w>(packed, out),)*
                _ => out.fill(0),
            }
        };
    }
    widths!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
}

#[inline(always)]
fn unpack_w<const W: usize>(packed: &[u8], out: &mut [u32]) {
    let mask = (1u64 << W) - 1;
    // Eight values fill W whole bytes: a group of eight is read from one W-byte window.
    let (groups, tail) = out.as_chunks_mut::<8>();
    for (g, group) in groups.iter_mut().enumerate() {
        let mut word = [0u8; 32];
        if let Some(b) = packed.get(g * W..g * W + W) {
            word[..W].copy_from_slice(b);
        }
        let bytes = &word;
        for (i, o) in group.iter_mut().enumerate() {
            let bit = i * W;
            let at = bit / 8;
            let v = u64::from_le_bytes([
                bytes[at],
                bytes[at + 1],
                bytes[at + 2],
                bytes[at + 3],
                bytes[at + 4],
                bytes[at + 5],
                bytes[at + 6],
                bytes[at + 7],
            ]);
            *o = ((v >> (bit % 8)) & mask) as u32;
        }
    }
    let base = groups.len() * 8 * W;
    for (i, o) in tail.iter_mut().enumerate() {
        let bit = base + i * W;
        let at = bit / 8;
        let v = packed[at.min(packed.len())..].iter().take(8).rev().fold(0u64, |a, b| a << 8 | u64::from(*b));
        *o = ((v >> (bit % 8)) & mask) as u32;
    }
}

impl<'a> Blocks<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    /// The next block of `out.len()` values (at most [`BLOCK`]).
    #[inline]
    pub(super) fn next(&mut self, out: &mut [u32]) -> Result<(), &'static str> {
        let len = out.len();
        let rest = &self.bytes[self.at..];
        let Some(&[w, e, h]) = rest.get(..3) else { return Err("a value block is cut short") };
        let (w, e, h) = (u32::from(w), usize::from(e), u32::from(h));
        if w + h > MAX_BITS || e > len || (e == 0 && h != 0) {
            return Err("a value block header is not valid");
        }
        let low = (len * w as usize).div_ceil(8);
        let high = (e * h as usize).div_ceil(8);
        let Some(body) = rest.get(3..3 + low + e + high) else { return Err("a value block is cut short") };
        let (packed, rest) = body.split_at(low);
        let (index, high_bits) = rest.split_at(e);
        unpack(packed, w, out);
        if e > 0 {
            let mut highs = [0u32; BLOCK];
            unpack(high_bits, h, &mut highs[..e]);
            let mut last = None;
            for (i, v) in index.iter().zip(&highs[..e]) {
                let i = usize::from(*i);
                if i >= len || last.is_some_and(|l| l >= i) {
                    return Err("the exceptions of a value block are not in order");
                }
                out[i] |= v << w;
                last = Some(i);
            }
        }
        self.at += 3 + low + e + high;
        Ok(())
    }

    /// Checks that every byte was read.
    pub(super) fn end(&self) -> Result<(), &'static str> {
        if self.at == self.bytes.len() { Ok(()) } else { Err("bytes after the last value block") }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of every width read back as written, across block edges and exceptions, and the
    /// bytes end with the last block; a byte more or less is refused.
    #[test]
    fn values_read_back_as_written() {
        let mut values: Vec<u32> = (0..24).flat_map(|b| [(1u32 << b) - 1, 1 << b, (1 << b) + 1]).collect();
        values.extend(
            (0..300u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 26) + u32::from(i % 37 == 0) * 70_000),
        );
        values.extend([0; 70]);
        values.extend([(1 << 24) - 1; 3]);
        let mut bytes = Vec::new();
        put(&values, &mut bytes);
        put(&[5, 0, 7], &mut bytes);
        let read = |bytes: &[u8]| -> Result<Vec<u32>, &'static str> {
            let mut r = Blocks::new(bytes);
            let mut out = vec![0; values.len() + 3];
            let (body, tail) = out.split_at_mut(values.len());
            for block in body.chunks_mut(BLOCK) {
                r.next(block)?;
            }
            r.next(tail)?;
            r.end()?;
            Ok(out)
        };
        let out = read(&bytes).unwrap();
        assert_eq!(out[..values.len()], values[..]);
        assert_eq!(out[values.len()..], [5, 0, 7]);
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(read(&longer).is_err());
        assert!(read(&bytes[..bytes.len() - 1]).is_err());
    }
}
