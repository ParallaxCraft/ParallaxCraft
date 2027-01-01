//! Layer 2: the matching of the match stage (C2; plans/fv/sparse.md §5.3, §5.4, plans/plan.md
//! §10 MVP-C2): pair selection, the exact descriptor search, two-view verification on rays,
//! tracks, the critical links and weak cuts of the view graph, the focal-start search, and the
//! tie-point selection. Pure functions of their inputs: no file or network access, no clock, no
//! thread-dependent result (D24). Written from the papers (D7):
//!
//! | Module | Method | Source |
//! | --- | --- | --- |
//! | [`pairs`] | All pairs, a list, by capture order, by position, by similarity, combined; canonical order; the budget per image and its shares | Design (sparse §5.3) |
//! | [`global`] | Global descriptor (VLAD with signed square root, normalisation per cluster, L2) in exact integer steps; exact cosine search | Jégou et al. 2010; Arandjelović and Zisserman 2013 |
//! | [`hnsw`] | Approximate cosine search for large blocks (hierarchical navigable small world graph), deterministic: levels from a hash of seed and image id, insertion in image-id order, ties by image id | Malkov and Yashunin 2020 |
//! | [`nearest`] | Exact k nearest in an implicit k-d tree, ties by image id | k-d tree (textbook); the tie rule is ours (sparse §5.3) |
//! | [`neighbours`] | The neighbour filter of a pair's matches: shared nearest neighbours in both images, no geometric model | Design (pxc-35qk) |
//! | [`search`] | Exact top-two search on tiles, location minimum, mutual and ratio tests | Lowe 2004 (ratio test); the exact integer form and the tiles are ours (sparse §5.4) |
//! | [`search_gpu`] | The same search on the GPU: a top two per key point in each direction, merged by location | Design (plans/speed.md §S4) |
//! | [`rescue`] | The rescue pass: pairs between the parts of the verified graph that no link or weak links alone join ([`graph::firm_parts`]), by similarity with a budget of their own and a cheap check on the largest locations | Design (sparse §5.3 "Rescue pass", "Cheap pair check"; pxc-kzxj) |
//! | [`shortlist`] | Cascade hashing with orthogonal projections and several buckets a table proposes; the exact search of the locations that pass the ratio test decides | Cheng et al. 2014; the probes: Lv et al. 2007; the exact second step is ours (sparse §5.4) |
//! | [`subset`] | The search policy of a match task (in its key); the strong-subset search of trial T-MATCH-0 (internal) | Design (sparse §5.4 "The default search is chosen by measurement") |
//! | [`verify`] | Essential matrix, ray homography, rotation; the fundamental matrix of two frame sensors; LO-RANSAC; inlier ladder; GRIC with the degeneracy margin | Nistér 2004; Stewénius et al. 2006; Hartley 1997; Hartley and Zisserman 2004; Chum et al. 2003; Torr 1998 (through `parallaxcraft-geometry`) |
//! | [`guided`] | The second pass of a verified pair in the band of its model, verified again | Hartley and Zisserman 2004; Shah, Srivastava, Narayanan 2015 (the idea); the band and its screen are ours (sparse §5.4) |
//! | [`tracks`] | Union-find over location matches in one total order | Tarjan 1975; Moulon and Monasse 2012 |
//! | [`graph`] | Critical links: bridges by low-link numbers, maximum spanning forest, cut counts by path accumulation, weak cuts, long loops by forest depth and lowest common ancestor | Tarjan 1974; Kruskal 1956; design (sparse §5.4 "Which links are critical") |
//! | [`focal`] | The focal-start search: candidate fields of view per model, scored by the inliers of a five-point essential matrix on rays at one threshold; a pair's support by its full verification | Design (sparse §5.1 "Start values" rule (3)); Nistér 2004; Kannala and Brandt 2006 (fisheye) |
//! | [`focal_plane`] | The focal length from one plane in several views, for the planar pairs of that search: an adjustment of the views per candidate field of view | Triggs 1998; Zhang 2000; the adjustment per candidate is ours (pxc-yu7y) |
//! | [`select`] | Tie-point limit: a minimum per image with a bounded surplus | Design (sparse §5.4, D14.16) |

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub mod focal;
pub mod focal_plane;
pub mod global;
pub mod graph;
pub mod guided;
pub mod hnsw;
pub mod nearest;
pub mod neighbours;
pub mod pairs;
pub mod rescue;
pub mod search;
pub mod search_gpu;
pub mod select;
pub mod shortlist;
pub mod subset;
pub mod tracks;
pub mod verify;

#[cfg(test)]
mod testscene;
