//! The chunk codecs (pxc-0j5a; plans/fv/platform.md §3.4 "Reader checks", §3.10 rule 6): a
//! bit-exact round trip of the coder and the record filter, and coded bytes that are refused as
//! damage of their chunk, never used and never a panic.

use std::borrow::Cow;

use parallaxcraft_artifact::codec::{self, Codec, Coder, Segment};
use parallaxcraft_artifact::container::{Container, ContainerWriter, ReadBudget, ReadError};
use parallaxcraft_artifact::{Integrity, NameRule, check_whole};

/// A small deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A chunk of segments of every lane size and mode, with values that drift slowly (as depths and
/// positions do) and noise in their low bytes, some special floats (NaN payloads, infinities,
/// zeros: the bits come back as they were), and runs of bytes with no structure.
fn chunk(rng: &mut Rng) -> (Vec<Segment>, Vec<u8>) {
    let mut layout = Vec::new();
    let mut bytes = Vec::new();
    for _ in 0..1 + rng.below(4) {
        let lane = [1u8, 2, 4, 8][rng.below(4) as usize];
        let lanes = 1 + rng.below(5) as u8;
        let records = rng.below(400) as usize;
        let start = bytes.len();
        let mut base = rng.next();
        for _ in 0..records {
            for _ in 0..lanes {
                base = base.wrapping_add(rng.below(1 << 10));
                let v = match rng.below(50) {
                    0 => f64::NAN.to_bits() ^ rng.below(1 << 20),
                    1 => f64::NEG_INFINITY.to_bits(),
                    2 => 0,
                    _ => base ^ rng.below(256),
                };
                bytes.extend_from_slice(&v.to_le_bytes()[..usize::from(lane)]);
            }
        }
        layout.push(match rng.below(4) {
            0 => Segment::bytes(bytes.len() - start),
            _ => Segment::numbers(bytes.len() - start, lane, lanes),
        });
        if rng.below(3) == 0 {
            let n = rng.below(100) as usize;
            bytes.extend((0..n).map(|_| rng.next() as u8));
            layout.push(Segment::bytes(n));
        }
    }
    (layout, bytes)
}

#[test]
fn the_coder_and_the_filter_give_back_the_same_bits() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut coded = 0;
    for _ in 0..300 {
        let (layout, bytes) = chunk(&mut rng);
        if let Some((codec, stored)) = codec::encode(Coder::Lz4, &layout, &bytes) {
            assert!(stored.len() < bytes.len(), "a coded chunk is never longer than its bytes");
            let back = codec::decode(codec, Cow::Borrowed(&stored), bytes.len() as u64).unwrap();
            assert_eq!(back, bytes, "{codec:?} {layout:?}");
            coded += 1;
        }
    }
    assert!(coded > 200, "most chunks were coded ({coded})");
    // Bytes with no structure that do not get shorter are stored as they are.
    let noise: Vec<u8> = (0..4096).map(|_| rng.next() as u8).collect();
    assert_eq!(codec::encode(Coder::Lz4, &[], &noise), None);
    assert_eq!(codec::encode(Coder::Lz4, &[Segment::numbers(4096, 4, 1)], &noise), None);
}

fn decode(c: Codec, b: &[u8], n: u64) -> Result<Vec<u8>, codec::CodecError> {
    codec::decode(c, Cow::Borrowed(b), n).map(Cow::into_owned)
}

#[test]
fn coded_bytes_that_break_a_rule_are_damage() {
    let floats: Vec<u8> = (0..2000u32).flat_map(|i| (1.0f32 + i as f32 * 1e-3).to_le_bytes()).collect();
    let layout = [Segment::numbers(floats.len(), 4, 1)];
    let (codec, stored) = codec::encode(Coder::Lz4, &layout, &floats).unwrap();
    assert_eq!(codec, Codec::FilteredLz4);
    let n = floats.len() as u64;
    assert_eq!(decode(codec, &stored, n).unwrap(), floats);

    // Another unpacked length than the table's: also a longer one, which is never written past.
    assert!(decode(codec, &stored, n - 4).is_err());
    assert!(decode(codec, &stored, n + 4).is_err());
    // Bytes after the coded stream, or a cut one: all stored bytes are used, and no more.
    assert!(decode(codec, &[&stored[..], &[0, 0]].concat(), n).is_err());
    assert!(decode(codec, &stored[..stored.len() - 3], n).is_err());
    // The layout: a count of 0, a length that is not whole records, a lane size of 3, an unknown
    // mode, a padding byte that is not zero.
    let mut bad_layouts = Vec::new();
    for (at, value) in [(0usize, 0u8), (4, 1), (12, 3), (14, 9), (15, 1)] {
        let mut b = stored.clone();
        b[at] = value;
        bad_layouts.push(b);
    }
    for b in &bad_layouts {
        assert!(decode(codec, b, n).is_err());
    }
    // Every single changed byte either fails or gives bytes of the table's length: never a panic
    // and never more bytes (the chunk hash in the table finds the rest).
    for i in 0..stored.len() {
        let mut b = stored.clone();
        b[i] ^= 0x5a;
        if let Ok(back) = decode(codec, &b, n) {
            assert_eq!(back.len() as u64, n);
        }
    }
    // An unfiltered LZ4 chunk with a damaged byte, the same.
    let text: Vec<u8> =
        (0..300).flat_map(|i| format!("{{\"view\":{i},\"depth\":1.25}}").into_bytes()).collect();
    let (lcodec, lstored) = codec::encode(Coder::Lz4, &[], &text).unwrap();
    assert_eq!(lcodec, Codec::Lz4);
    let n = text.len() as u64;
    assert_eq!(decode(lcodec, &lstored, n).unwrap(), text);
    for i in 0..lstored.len() {
        let mut b = lstored.clone();
        b[i] ^= 0x5a;
        if let Ok(back) = decode(lcodec, &b, n) {
            assert_eq!(back.len() as u64, n);
        }
    }
}

#[test]
fn a_coded_container_is_named_checked_and_read_by_chunk() {
    let depths: Vec<u8> =
        (0..4096u32).flat_map(|i| (10.0f32 + (i % 64) as f32 * 0.01).to_le_bytes()).collect();
    let build = |coder: Coder| {
        let mut w = ContainerWriter::new("test.coded", 1).unwrap().with_coder(coder);
        w.records(5, 4096, depths.clone(), 4, 1).unwrap();
        w.chunk(6, 1, b"{\"a\":1}".to_vec()).unwrap();
        w.finish().unwrap()
    };
    let (plain_name, plain) = build(Coder::None);
    let (name, bytes) = build(Coder::Lz4);
    assert_ne!(name, plain_name, "the name covers the stored bytes");
    assert!(bytes.len() < plain.len() / 2, "{} of {}", bytes.len(), plain.len());
    assert_eq!(build(Coder::Lz4), (name, bytes.clone()), "the same content gives the same bytes");

    let c = Container::parse(&bytes, Some(&name), &ReadBudget::unlimited()).unwrap();
    let e = *c.entry(5).unwrap();
    assert_eq!((e.codec, e.unpacked_len), (Codec::FilteredLz4, depths.len() as u64));
    assert_eq!(c.entry(6).unwrap().codec, Codec::None, "a short chunk is stored as it is");
    assert_eq!(&c.chunk(5, &ReadBudget::unlimited()).unwrap()[..], &depths[..]);
    // The budget counts the stored bytes, the output and the filter's buffer.
    let needed = e.stored_len + 2 * e.unpacked_len;
    assert_eq!(e.read_bytes(), needed);
    assert!(matches!(c.chunk(5, &ReadBudget { bytes: needed - 1 }), Err(ReadError::OverBudget { .. })));
    assert!(c.chunk(5, &ReadBudget { bytes: needed }).is_ok());
    assert_eq!(check_whole(&name, &bytes), Integrity::Valid(NameRule::Container));
    for i in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[i] ^= 0x41;
        assert!(matches!(check_whole(&name, &bad), Integrity::Damaged(_)), "a change at byte {i}");
    }
}

/// The whole check of a container walks each LZ4 block without its output (pxc-aroh): it must
/// accept exactly the stored bytes that the decoder accepts, or a put would store bytes that no
/// reader can decode, or refuse good ones. Coded chunks, single changed bytes, cut and longer
/// streams, other unpacked lengths, and bytes that are no LZ4 at all.
#[test]
fn the_chunk_check_accepts_what_the_decoder_accepts() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let same = |c: Codec, b: &[u8], n: u64| {
        let decoded = decode(c, b, n).is_ok();
        assert_eq!(codec::check(c, b, n).is_ok(), decoded, "{c:?}, {} stored bytes, {n} unpacked", b.len());
        decoded
    };
    let (mut cases, mut accepted) = (0, 0);
    for _ in 0..60 {
        let (layout, bytes) = chunk(&mut rng);
        let Some((c, stored)) = codec::encode(Coder::Lz4, &layout, &bytes) else { continue };
        let n = bytes.len() as u64;
        let plain = codec::encode(Coder::Lz4, &[], &bytes).map(|x| x.1);
        for (c, stored) in [(c, stored)].into_iter().chain(plain.map(|p| (Codec::Lz4, p))) {
            assert!(same(c, &stored, n));
            for d in [1, 4, 19] {
                same(c, &stored, n + d);
                same(c, &stored, n.saturating_sub(d));
            }
            for _ in 0..40 {
                let mut b = stored.clone();
                let i = rng.below(b.len() as u64) as usize;
                b[i] = match rng.below(3) {
                    0 => b[i] ^ (1 << rng.below(8)),
                    1 => 0xFF,
                    _ => rng.next() as u8,
                };
                accepted += usize::from(same(c, &b, n));
                let cut = rng.below(b.len() as u64) as usize;
                same(c, &stored[..cut], n);
                same(c, &[&stored[..], &[rng.next() as u8]].concat(), n);
                cases += 4;
            }
        }
    }
    for _ in 0..2000 {
        let b: Vec<u8> = (0..rng.below(40)).map(|_| rng.next() as u8).collect();
        same(Codec::Lz4, &b, rng.below(80));
        cases += 1;
    }
    assert!(cases > 10_000 && accepted > 100, "{cases} cases, {accepted} changed streams decoded");
}
