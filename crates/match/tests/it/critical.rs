//! The critical links of the view graph (plans/fv/sparse.md §5.4 "Which links are critical"; "A
//! pair test is not proof").

use parallaxcraft_match::graph::{self, CriticalSettings, Link, LinkClass};

/// Every pair of `images`, with the quality `quality(a, b)`.
fn dense(images: &[u32], quality: impl Fn(u32, u32) -> u32) -> Vec<Link> {
    let mut links = Vec::new();
    for (i, &a) in images.iter().enumerate() {
        for &b in &images[i + 1..] {
            links.push(Link { a, b, quality: quality(a, b) });
        }
    }
    links
}

fn link(a: u32, b: u32, quality: u32) -> Link {
    Link { a, b, quality }
}

/// A case: its name, image count, links, settings, and critical links by image pair.
type Case = (&'static str, usize, Vec<Link>, CriticalSettings, Vec<(u32, u32, LinkClass)>);

/// A table of graphs with their critical links (every other link is ordinary); each is also
/// classified with its links in reverse order, which must give the same class to each link.
#[test]
fn critical_links_are_provisional() {
    use LinkClass::{Bridge, LongLoop, WeakCut};
    let groups = || [dense(&[0, 1, 2, 3], |_, _| 60), dense(&[4, 5, 6, 7], |_, _| 60)].concat();
    let ring: Vec<Link> = (0..7).map(|i| link(i, i + 1, 50)).chain([link(0, 7, 10)]).collect();
    let standard = CriticalSettings::default();
    let cases: Vec<Case> = vec![
        (
            "two strong groups joined by one false link: a bridge",
            8,
            [groups(), vec![link(3, 4, 2)]].concat(),
            standard,
            vec![(3, 4, Bridge)],
        ),
        (
            "two strong groups joined by two false links: neither may shape the other's test",
            8,
            [groups(), vec![link(3, 4, 2), link(2, 5, 2)]].concat(),
            standard,
            vec![(3, 4, WeakCut { links: 2 }), (2, 5, WeakCut { links: 2 })],
        ),
        (
            "a corridor tree (a chain and one image off it): a valid chain can always grow",
            7,
            vec![
                link(0, 1, 90),
                link(1, 2, 40),
                link(2, 3, 70),
                link(3, 4, 20),
                link(4, 5, 80),
                link(2, 6, 30),
            ],
            standard,
            vec![],
        ),
        (
            "a strong group with a tail of two images: a bridge with a weak side is ordinary",
            6,
            [dense(&[0, 1, 2, 3], |_, _| 60), vec![link(3, 4, 25), link(4, 5, 25)]].concat(),
            standard,
            vec![],
        ),
        (
            "two strong groups joined by a chain of two images: held at its weakest link only",
            10,
            [groups(), vec![link(3, 8, 40), link(8, 9, 20), link(4, 9, 30)]].concat(),
            standard,
            vec![(8, 9, Bridge)],
        ),
        (
            "a loop of two strong groups and two chains: one link of each chain is held",
            11,
            [
                groups(),
                vec![link(3, 8, 40), link(8, 9, 20), link(4, 9, 30), link(0, 10, 25), link(7, 10, 35)],
            ]
            .concat(),
            standard,
            vec![(8, 9, WeakCut { links: 2 }), (0, 10, WeakCut { links: 2 })],
        ),
        ("a triangle", 3, vec![link(0, 1, 30), link(1, 2, 20), link(0, 2, 10)], standard, vec![]),
        (
            "a triangle, hop limit 0 (counts as 2)",
            3,
            vec![link(0, 1, 30), link(1, 2, 20), link(0, 2, 10)],
            CriticalSettings { hop_limit: 0, ..standard },
            vec![],
        ),
        (
            "a ring of eight closed by its weakest link",
            8,
            ring.clone(),
            standard,
            vec![(0, 7, LongLoop { hops: 7 })],
        ),
        ("the ring with a hop limit of 7", 8, ring, CriticalSettings { hop_limit: 7, ..standard }, vec![]),
        ("a dense group of equal links", 5, dense(&[0, 1, 2, 3, 4], |_, _| 60), standard, vec![]),
        (
            "a dense group whose forest is a chain: its long forest paths lie on short cycles",
            6,
            dense(&[0, 1, 2, 3, 4, 5], |a, b| 100 - 10 * (b - a)),
            standard,
            vec![],
        ),
    ];
    for (name, images, links, settings, critical) in cases {
        let expected: Vec<LinkClass> = links
            .iter()
            .map(|l| critical.iter().find(|c| (c.0, c.1) == (l.a, l.b)).map_or(LinkClass::Ordinary, |c| c.2))
            .collect();
        assert_eq!(graph::classify(images, &links, &settings), expected, "{name}");
        let reversed: Vec<Link> = links.iter().rev().copied().collect();
        let mut back = graph::classify(images, &reversed, &settings);
        back.reverse();
        assert_eq!(back, expected, "{name}, links in reverse order");
    }
}

/// The parts that the rescue pass looks between (sparse §5.3 "Rescue pass"): a weak link splits its
/// groups, also where a link that closes a long loop crosses the same cut and hides it (the block
/// of pxc-ixjw, which stayed on two links); three links that share photos, and a photo on one
/// link, are no weak place. A miss leaves two groups on a link that orientation may refuse; a
/// split too many checks pairs all over a sound block.
#[test]
fn firm_parts_split_at_weak_links() {
    let settings = CriticalSettings::default();
    let parts = |images: usize, links: &[Link]| graph::firm_parts(images, links, &settings);
    let groups = [dense(&[0, 1, 2, 3], |_, _| 60), dense(&[4, 5, 6, 7], |_, _| 60)].concat();
    let split: Vec<Vec<u32>> = vec![(0..4).collect(), (4..8).collect()];
    let across = [link(3, 4, 40), link(2, 4, 30), link(3, 5, 20)];
    assert_eq!(parts(8, &groups), split, "no link");
    assert_eq!(parts(8, &[&groups[..], &across[..1]].concat()), split, "one link");
    assert_eq!(parts(8, &[&groups[..], &across[..2]].concat()), split, "two links");
    assert_eq!(parts(8, &[&groups[..], &across[..]].concat()), [(0..8).collect::<Vec<u32>>()], "three links");
    // Three links with no photo in common close long cycles only: the tracks take one of them.
    let apart = [link(3, 4, 40), link(2, 5, 30), link(1, 6, 20)];
    assert_eq!(parts(8, &[&groups[..], &apart[..]].concat()), split, "three links apart");
    // Photo 8 hangs on one link, photo 9 has none.
    let hanging = [&groups[..], &across[..], &[link(7, 8, 20)]].concat();
    assert_eq!(parts(10, &hanging), [(0..9).collect::<Vec<u32>>(), vec![9]]);

    // Two walks of ten photos, each photo linked to the next three; two links join the walks where
    // they meet, and one closes the long loop from the first photo to the last.
    let walk = |from: u32| {
        let next = (from..from + 9).map(|i| link(i, i + 1, 90));
        let further = (from..from + 8).map(|i| link(i, i + 2, 50));
        next.chain(further).chain((from..from + 7).map(|i| link(i, i + 3, 45))).collect::<Vec<_>>()
    };
    let mut links = [walk(0), walk(10), vec![link(9, 10, 40), link(8, 10, 30), link(0, 19, 20)]].concat();
    assert!(graph::weak_cuts(20, &links).is_empty(), "the long loop hides the cut");
    let walks: Vec<Vec<u32>> = vec![(0..10).collect(), (10..20).collect()];
    assert_eq!(parts(20, &links), walks);
    links.reverse();
    assert_eq!(parts(20, &links), walks, "links in reverse order");
}
