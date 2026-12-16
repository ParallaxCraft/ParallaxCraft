//! Contract tests of the artifact container (plans/fv/platform.md §3.4: "One container
//! format", "Reader checks", "Integrity outcomes", "Versions").

mod codec;

use std::collections::BTreeMap;

use parallaxcraft_artifact::container::{
    Container, ContainerWriter, HEADER_LEN, ReadBudget, ReadError, Reference, ReferenceKind, container_name,
};
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_artifact::{Integrity, NameRule, check_whole, plain_hash};
use parallaxcraft_types::{ContentHash, SolutionStatus};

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
