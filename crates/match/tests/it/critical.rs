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
