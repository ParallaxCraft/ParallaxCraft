//! Tier-0 cases of "Use the changed photos" (plans/fv/app.md §2.10 W10; plans/fv/platform.md
//! §5.16), through the engine on tiny photos: other bytes at a known path are used only when the
//! user accepts exactly those bytes, and a photo whose bytes come back is used again.

use std::fs;

use parallaxcraft_engine::EngineError;
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_pipeline::stages::c01_ingest::{ImageOutcome, ImageRecord, Inventory};
use parallaxcraft_types::ContentHash;

use super::{BODY, ingest, jpeg, two_photos};

fn head(h: &StageHarness) -> ContentHash {
    let project = h.engine().project();
    project.current_revision(&project.replay().unwrap()).unwrap().0
}

fn image(inv: &Inventory, label: &str) -> ImageRecord {
    inv.images.iter().find(|i| i.label == label).unwrap().clone()
}

/// Other bytes at the path of `a` stay "source changed" until the choice; the choice names those
/// bytes, makes the current products out of date, and the next ingest takes them as `a`'s (same
/// id and label). Bytes other than the accepted ones stay changed; a choice made on an image list
/// that changed since is a conflict. A photo whose bytes come back (after "source changed" or
/// "not listed") is used again: before this rule it stayed out for good.
#[test]
fn changed_photos_are_used_only_when_accepted() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = two_photos(tmp.path());
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    h.add_source(&tree).unwrap();
    let (_, first) = ingest(&mut h);
    let a = image(&first, "a");

    fs::write(tree.join("a.jpg"), jpeg(9, &BODY)).unwrap();
    let (_, second) = ingest(&mut h);
    let ImageOutcome::SourceChanged { now } = image(&second, "a").outcome else {
        panic!("other bytes at a.jpg: {:?}", image(&second, "a"))
    };
    assert!(!image(&second, "a").eligible);
    let refused = h.engine_mut().use_changed(&["b".into()], None, "u0/use").unwrap_err();
    assert!(refused.to_string().contains("not marked"), "{refused}");

    let seen = head(&h);
    let used = h.engine_mut().use_changed(&[], Some(&seen), "u1/use").unwrap();
    assert!(used.changed && used.out_of_date > 0, "{used:?}");
    assert_eq!(used.images, [("a".to_string(), now)]);
    let project = h.engine().project();
    let revision = project.read_revision(&used.revision).unwrap();
    let block = revision.block(1).unwrap();
    assert!(block.products.iter().filter(|p| p.current).all(|p| p.out_of_date.is_some()), "{block:?}");
    assert_eq!(h.engine_mut().use_changed(&[], Some(&seen), "u1/use").unwrap().revision, used.revision);

    let (_, third) = ingest(&mut h);
    let a3 = image(&third, "a");
    assert_eq!(
        (a3.id, a3.outcome.clone(), a3.eligible, a3.content.hash),
        (a.id, ImageOutcome::Ok, true, now)
    );
    assert_eq!(a3.physical, format!("content:{now}"));
    let conflict = h.engine_mut().use_changed(&[], Some(&seen), "u2/use").unwrap_err();
    assert!(matches!(conflict, EngineError::Conflict(_)), "{conflict}");

    // Bytes other than the accepted ones: changed again, never taken in silence.
    fs::write(tree.join("a.jpg"), jpeg(10, &BODY)).unwrap();
    let (_, fourth) = ingest(&mut h);
    assert!(matches!(image(&fourth, "a").outcome, ImageOutcome::SourceChanged { .. }));
    // The bytes come back, and a removed photo comes back: both are used again.
    fs::write(tree.join("a.jpg"), jpeg(9, &BODY)).unwrap();
    let b = fs::read(tree.join("b.jpg")).unwrap();
    fs::remove_file(tree.join("b.jpg")).unwrap();
    let (_, fifth) = ingest(&mut h);
    assert_eq!(image(&fifth, "b").outcome, ImageOutcome::NotListed);
    fs::write(tree.join("b.jpg"), b).unwrap();
    let (_, sixth) = ingest(&mut h);
    for label in ["a", "b"] {
        let i = image(&sixth, label);
        assert!(i.eligible && i.outcome == ImageOutcome::Ok && i.representative == Some(i.id), "{i:?}");
    }
}
