//! Contract tests of the artifact container (plans/fv/platform.md §3.4: "One container
//! format", "Reader checks", "Integrity outcomes", "Versions").

mod codec;

use std::collections::BTreeMap;

use parallaxcraft_artifact::container::{
    Container, ContainerWriter, HEADER_LEN, ReadBudget, ReadError, Reference, ReferenceKind, container_name,
};
use parallaxcraft_artifact::matches::{Observation, TrackImage, Tracks, TracksHeader, TracksTable};
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_artifact::{Integrity, NameRule, check_whole, plain_hash};
use parallaxcraft_types::{ContentHash, ImageId, SolutionStatus};

fn sample(order_reversed: bool) -> (ContentHash, Vec<u8>) {
    let mut w = ContainerWriter::new("test.kind", 3).unwrap();
    let chunks: [(u32, &[u8]); 3] = [(7, b"seven bytes"), (2, b"ab"), (40, b"")];
    let mut list: Vec<_> = chunks.to_vec();
    if order_reversed {
        list.reverse();
    }
    for (id, bytes) in list {
        w.chunk(id, bytes.len() as u64, bytes.to_vec()).unwrap();
    }
    w.reference(plain_hash(b"needed"), ReferenceKind::NeedsBytes);
    w.reference(plain_hash(b"provenance"), ReferenceKind::Provenance);
    w.finish().unwrap()
}

/// The observations of some tracks, read in parts of any length (pxc-jp5z), give the tracks of
/// the whole read, each once and in order; bytes that end inside a track, or an observation
/// of another track, are refused.
#[test]
fn tracks_come_whole_from_any_parts_of_their_observations() {
    let image = |k: u32| TrackImage {
        image: ImageId(u64::from(k) + 10),
        width: 100,
        height: 80,
        features: Some(plain_hash(&k.to_le_bytes())),
        absent: None,
        locations: 50,
        keypoints: 50,
        tracks: 1,
        low_coverage: false,
    };
    let mut t = Tracks {
        header: TracksHeader {
            method: "test".into(),
            images: (0..5).map(image).collect(),
            pairs: vec![],
            weak_cuts: vec![],
            joined: 0,
            rejected: 0,
            masked: 0,
            starts: vec![],
            tie_masks: vec![],
        },
        observations: vec![],
        spans: vec![],
        stationary: (0..40).map(|k| k % 7 == 0).collect(),
    };
    for track in 0..40 {
        let len = 2 + track % 4;
        t.spans.push((t.observations.len() as u32, len));
        t.observations.extend((0..len).map(|image| Observation {
            track,
            image,
            location: track + image,
            x: track as f32 / 3.0,
            y: -(image as f32),
            sigma: 1.5,
        }));
    }
    let (name, bytes) = t.clone().encode().unwrap();
    let budget = ReadBudget::unlimited();
    let c = Container::parse(&bytes, Some(&name), &budget).unwrap();
    let chunks: Vec<_> =
        TracksTable::chunks_of(c.head()).iter().map(|id| c.chunk(*id, &budget).unwrap()).collect();
    let table = TracksTable::decode_chunks(c.head(), &chunks).unwrap();
    assert_eq!((&table.header, &table.spans, &table.stationary), (&t.header, &t.spans, &t.stationary));
    let stored = c.chunk(TracksTable::OBSERVATIONS, &budget).unwrap();
    for part in [1, 7, 23, 24, 25, 100, stored.len()] {
        let mut stream = table.observations();
        let (mut ids, mut read) = (vec![], vec![]);
        for bytes in stored.chunks(part) {
            stream
                .feed(bytes, &mut |k, obs| {
                    ids.push(k);
                    read.extend_from_slice(obs);
                })
                .unwrap();
        }
        stream.finish().unwrap();
        assert_eq!(ids, (0..40).collect::<Vec<_>>(), "parts of {part} bytes");
        assert_eq!(read, t.observations, "parts of {part} bytes");
    }
    let mut short = table.observations();
    short.feed(&stored[..stored.len() - 24], &mut |_, _| ()).unwrap();
    assert!(short.finish().is_err());
    // The first observation says that it is of track 1.
    let mut other = stored.to_vec();
    other[0] = 1;
    assert!(table.observations().feed(&other, &mut |_, _| ()).is_err());
}

#[test]
fn container_name_covers_every_byte() {
    // The bytes depend on the content only, not on the order of the writer calls (D24).
    let (name, bytes) = sample(false);
    assert_eq!(sample(true), (name, bytes.clone()));

    let c = Container::parse(&bytes, Some(&name), &ReadBudget::unlimited()).unwrap();
    let last = c.entries().last().unwrap();
    assert_eq!(last.offset + last.stored_len, bytes.len() as u64, "the last chunk ends the container");
    assert!(c.entries().iter().all(|e| e.offset % 8 == 0), "chunks start 8-byte aligned");
    assert_eq!((c.kind(), c.schema_version()), ("test.kind", 3));
    let ids: Vec<u32> = c.entries().iter().map(|e| e.id).collect();
    assert_eq!(ids, [0, 2, 7, 40]);
    assert_eq!(&c.chunk(7, &ReadBudget::unlimited()).unwrap()[..], b"seven bytes");
    let mut refs = vec![
        Reference { target: plain_hash(b"needed"), kind: ReferenceKind::NeedsBytes },
        Reference { target: plain_hash(b"provenance"), kind: ReferenceKind::Provenance },
    ];
    refs.sort();
    assert_eq!(c.references(&ReadBudget::unlimited()).unwrap(), refs);
    assert_eq!(check_whole(&name, &bytes), Integrity::Valid(NameRule::Container));

    // A valid size above the budget is a resource error, not damage.
    let over = c.chunk(7, &ReadBudget { bytes: 4 }).unwrap_err();
    assert!(matches!(over, ReadError::OverBudget { .. }) && !over.is_damage());

    // Every single changed byte (header, table, chunk, padding) is damage under the old name.
    for i in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[i] ^= 0x41;
        assert!(
            matches!(check_whole(&name, &bad), Integrity::Damaged(_)),
            "a change at byte {i} was not found"
        );
    }
    // A cut or an extension too.
    assert!(matches!(check_whole(&name, &bytes[..bytes.len() - 1]), Integrity::Damaged(_)));
    let mut longer = bytes.clone();
    longer.extend_from_slice(&[0; 8]);
    assert!(matches!(check_whole(&name, &longer), Integrity::Damaged(_)));
}

#[test]
fn unknown_version_is_not_damage_and_damage_is_not_an_unknown_version() {
    let (name, bytes) = sample(false);
    // A container from a later build: version 2, with its own valid name.
    let mut later = bytes.clone();
    later[8] = 2;
    let table_end = HEADER_LEN + 4 * 80;
    let later_name = container_name(&later[..table_end]);
    assert!(matches!(check_whole(&later_name, &later), Integrity::UnsupportedVersion(_)));
    // The same bytes under the old name are damage: the name is checked before the version.
    assert!(matches!(check_whole(&name, &later), Integrity::Damaged(_)));
    // A plain file is named by its plain hash.
    assert_eq!(check_whole(&plain_hash(b"plain"), b"plain"), Integrity::Valid(NameRule::Plain));
}

#[test]
fn product_header_is_canonical_content_only() {
    let content = |payloads: Vec<RoleHash>| ProductContent {
        product: "stub.c1".into(),
        product_version: 1,
        payloads,
        inputs: vec![RoleHash { role: "images".into(), hash: plain_hash(b"in") }],
        frame: None,
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: BTreeMap::from([("images".to_string(), "28".to_string())]),
        items: ItemTally { planned: 28, with_result: 28, missing: BTreeMap::new() },
        limits: vec![],
    };
    let a = RoleHash { role: "a".into(), hash: plain_hash(b"a") };
    let b = RoleHash { role: "b".into(), hash: plain_hash(b"b") };
    let (name, bytes) = content(vec![b.clone(), a.clone()]).encode().unwrap();
    // The same content in another list order has the same name.
    assert_eq!(content(vec![a.clone(), b.clone()]).encode().unwrap().0, name);
    let back = ProductContent::decode(&name, &bytes).unwrap();
    assert_eq!(back, content(vec![a, b]));
    // Payloads are needed bytes, inputs are provenance only.
    let c = Container::parse(&bytes, Some(&name), &ReadBudget::unlimited()).unwrap();
    let refs = c.references(&ReadBudget::unlimited()).unwrap();
    assert_eq!(refs.iter().filter(|r| r.kind == ReferenceKind::NeedsBytes).count(), 2);
    assert_eq!(refs.iter().filter(|r| r.kind == ReferenceKind::Provenance).count(), 1);
}
