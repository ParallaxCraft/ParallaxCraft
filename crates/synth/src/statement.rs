//! The statement of a scene (plans/fv/evaluation.md §8.3 "Hard-case manifests", "Manifest
//! fields", the pair recall bullet, "Fisheye full-field case"; plan §8.7 rules 1 to 3): what a
//! run must give, fixed when the fixture is made and checked once at the truth. The catalog
//! states the authored part ([`Authored`]); [`check`] computes the rest from the truth and
//! refuses a scene whose authored claims do not hold.

use nalgebra::Vector3;
use parallaxcraft_types::sensor::FrameTerm;
use serde::{Deserialize, Serialize};

use crate::catalog::Built;
use crate::observe::{self, Sample};
use crate::scene::Surface;
use crate::{SceneSpec, StartRule, SynthError};

/// The expected solution status.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// A valid reconstruction of every camera.
    Valid,
    /// A partial result: the components and the unresolved quantities stated.
    Partial,
    /// A refusal of the stated product.
    Refusal,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outcome {
    pub status: Status,
    pub text: String,
}

/// How the shared points of a pair are counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Graph {
    /// The useful pairs join every shot.
    Connected,
    /// No useful pair joins two groups.
    GroupsApart,
}

/// The authored rule of a two-group case: what joins the groups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkRule {
    /// The pairs across the groups with at least `min_shared` points: at least, at most.
    pub useful_pairs: (usize, usize),
    /// All shared points across the groups, counted over every pair: at least, at most.
    pub points: (usize, usize),
    /// Every shared point across the groups lies on this box (the line of the line case), and
    /// the observability check takes those points on its axis (`a`, `b`).
    pub line: Option<(usize, Vector3<f64>, Vector3<f64>)>,
}

/// The authored rule of a case that the end sequence separates (plans/fv/sparse.md §5.5
/// "End"): the bridge shots and the rules that remove them, with the defaults of "Adding
/// images" (Proposal: N_min 15; spread: at least 3 cells of a 4 × 4 grid of the image).
#[derive(Clone, Debug, PartialEq)]
pub struct EndRule {
    /// The shots that the end rules remove, and the reason of each (`too_few_inliers`,
    /// `poor_inlier_spread`).
    pub removed: Vec<(usize, &'static str)>,
    pub min_pose_points: usize,
    pub spread_cells: usize,
}

/// A rectangle of a surface: `corner + s·u + t·v`, `s, t` in [0, 1], with its normal.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionSpec {
    pub name: String,
    pub products: Vec<String>,
    pub corner: Vector3<f64>,
    pub u: Vector3<f64>,
    pub v: Vector3<f64>,
    pub normal: Vector3<f64>,
}

impl RegionSpec {
    fn points(&self) -> Vec<Vector3<f64>> {
        let n = 5;
        (0..n)
            .flat_map(|i| {
                (0..n).map(move |j| {
                    self.corner
                        + self.u * (f64::from(i) / f64::from(n - 1))
                        + self.v * (f64::from(j) / f64::from(n - 1))
                })
            })
            .collect()
    }
}

/// The authored part of the fisheye full-field case (D19).
#[derive(Clone, Debug, PartialEq)]
pub struct FullFieldSpec {
    /// The outer field starts at this field angle (degrees).
    pub outer_deg: f64,
    /// The required connection (groups 0 and 1): its shared points over the whole field, at
    /// least; over the central field only, at most.
    pub min_link_points: usize,
    pub max_central_link_points: usize,
    /// Regions that need the outer field: each seen by two physical images or more, by fewer
    /// than two through the central field.
    pub required: Vec<RegionSpec>,
    /// The region seen by exactly `confidence − 1` physical images, below the requested
    /// confidence, covered twice by the virtual views of shot `overlap_shot`.
    pub confidence_region: RegionSpec,
    pub confidence: usize,
    pub overlap_shot: usize,
    /// The largest angle of the region's rays from a face boundary of `overlap_shot`.
    pub overlap_deg: f64,
}

/// The authored statement of a scene (the catalog writes it before any render).
#[derive(Clone, Debug, PartialEq)]
pub struct Authored {
    pub purpose: String,
    pub outcome: Outcome,
    /// The components of the result, by group: one component of all when false.
    pub components_by_group: bool,
    pub graph: Graph,
    /// The shared sample points that make a pair useful.
    pub min_shared: usize,
    /// The sample grid per shot (columns).
    pub grid: u32,
    /// The expected unobservable quantities (sorted), with the default free set; `None`: no
    /// observability statement.
    pub unobservable: Option<Vec<&'static str>>,
    /// The same with every calibration term held at its true value; `None`: not checked.
    pub unobservable_held: Option<Vec<&'static str>>,
    pub link: Option<LinkRule>,
    pub full_field: Option<FullFieldSpec>,
    pub end: Option<EndRule>,
    pub false_connections: Vec<String>,
    pub notes: Vec<String>,
}

impl Authored {
    /// A scene that a correct method reconstructs whole.
    pub fn valid(purpose: &str) -> Self {
        Authored {
            purpose: purpose.into(),
            outcome: Outcome {
                status: Status::Valid,
                text: "a valid reconstruction of every camera in one component".into(),
            },
            components_by_group: false,
            graph: Graph::Connected,
            min_shared: 20,
            grid: 40,
            unobservable: None,
            unobservable_held: None,
            link: None,
            full_field: None,
            end: None,
            false_connections: Vec::new(),
            notes: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsefulPair {
    pub a: String,
    pub b: String,
    pub shared: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservabilityStatement {
    /// The free calibration terms of the one sensor.
    pub free: Vec<String>,
    pub datum: String,
    pub scaling: String,
    /// The quantities that the observations do not fix (checked at the truth).
    pub unobservable: Vec<String>,
    /// The quantities that stay unobservable with every calibration term held.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unobservable_with_calibration_held: Option<Vec<String>>,
    pub null_directions: usize,
    pub largest_null: f64,
    pub smallest_kept: f64,
    pub points: usize,
    pub observations: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkStatement {
    /// The pairs across the groups with any shared point.
    pub pairs: Vec<UsefulPair>,
    /// The shared points across the groups, over every pair.
    pub points: usize,
    /// Whether every shared point across the groups lies on one line (the rod).
    pub on_one_line: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionStatement {
    pub name: String,
    pub products: Vec<String>,
    /// The four corners, in the world frame.
    pub corners: Vec<[f64; 3]>,
    /// Over the region's 25 check points: the fewest and the most distinct physical images
    /// that see a point, and the fewest through the central field only.
    pub min_support: usize,
    pub max_support: usize,
    pub min_central_support: usize,
    /// The field angles of its observations, degrees.
    pub min_theta_deg: f64,
    pub max_theta_deg: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FullFieldStatement {
    pub outer_field_deg: f64,
    /// Shared points of the required connection (groups 0 and 1), whole field and central
    /// field only.
    pub link_points: usize,
    pub link_points_central: usize,
    /// The observations of the scene's samples past 90° from the axis.
    pub observations_past_90: usize,
    pub required_regions: Vec<RegionStatement>,
    pub confidence_region: RegionStatement,
    /// The requested confidence (distinct physical images) of the dense product.
    pub requested_confidence: usize,
    /// The shot whose overlapping virtual views both cover the confidence region, the two
    /// faces (by the axes of `docs/conventions.md`), and the largest angle of the region's
    /// rays from their boundary, degrees.
    pub overlap_shot: String,
    pub overlap_faces: [String; 2],
    pub overlap_max_deg: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemovedShot {
    pub shot: String,
    /// The rule that fails: `too_few_inliers` or `poor_inlier_spread`.
    pub reason: String,
    /// Its observations of points that two shots or more still see, and the cells of the
    /// 4 × 4 grid of the image that they cover, when it was removed.
    pub observations: usize,
    pub cells: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndStatement {
    pub min_pose_points: usize,
    pub spread_cells: usize,
    /// The components of the useful pairs with every shot, and without the removed shots.
    pub pair_components: Vec<Vec<String>>,
    pub pair_components_without_removed: Vec<Vec<String>>,
    /// The shots that the end rules remove at the truth, in the order of removal.
    pub removed: Vec<RemovedShot>,
    /// The points that lose their second image when they go.
    pub points_removed: usize,
    /// The components that remain, joined by any shared point.
    pub components: Vec<Vec<String>>,
}

/// The statement written into the generator manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statement {
    pub purpose: String,
    pub outcome: Outcome,
    /// The start of the run, from the photos only (never a truth value).
    pub start: String,
    pub usable_region: String,
    /// How shared points are counted.
    pub sampling: String,
    pub min_shared: usize,
    /// The camera groups of the capture (one group for most scenes).
    pub groups: Vec<Vec<String>>,
    /// The components that the result must recover.
    pub components: Vec<Vec<String>>,
    /// Pairs with at least `min_shared` shared truly visible sample points: the denominator of
    /// pair recall.
    pub useful_pairs: Vec<UsefulPair>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observability: Option<ObservabilityStatement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<LinkStatement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_field: Option<FullFieldStatement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<EndStatement>,
    #[serde(default)]
    pub false_connections: Vec<String>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// The default free set of plans/fv/sparse.md §5.6.
pub const DEFAULT_FREE: [FrameTerm; 8] = [
    FrameTerm::F,
    FrameTerm::Cx,
    FrameTerm::Cy,
    FrameTerm::K1,
    FrameTerm::K2,
    FrameTerm::K3,
    FrameTerm::P1,
    FrameTerm::P2,
];

/// The most points of the observability check; points across the groups come first.
const OBSERVABILITY_POINTS: usize = 160;

/// Computes the statement of `built` and checks its authored claims at the truth.
pub fn check(spec: &SceneSpec, built: &Built) -> Result<Statement, SynthError> {
    let fail = |reason: String| SynthError::Statement { scene: spec.name.clone(), reason };
    let a = &built.authored;
    let shots = &built.shots;
    let labels: Vec<String> = shots.iter().map(|s| s.label.clone()).collect();
    let cams = observe::cameras(shots)?;
    let samples = observe::pool(&built.scene, shots, &cams, a.grid);
    let counts = observe::pair_counts(&samples, |_| true);
    let useful: Vec<(usize, usize)> =
        counts.iter().filter(|(_, c)| **c >= a.min_shared).map(|(k, _)| *k).collect();
    let graph = observe::components(shots.len(), useful.iter().copied());
    let n_groups = shots.iter().map(|s| usize::from(s.group)).max().unwrap_or(0) + 1;
    let groups: Vec<Vec<usize>> = (0..n_groups)
        .map(|g| (0..shots.len()).filter(|&i| usize::from(shots[i].group) == g).collect())
        .collect();
    let cross = |(i, j): (usize, usize)| shots[i].group != shots[j].group;
    match a.graph {
        Graph::Connected if graph.len() != 1 => {
            return Err(fail(format!(
                "the useful pairs leave {} components: {:?}",
                graph.len(),
                names(&graph, &labels)
            )));
        }
        Graph::GroupsApart if useful.iter().any(|&p| cross(p)) => {
            return Err(fail("a useful pair joins two groups".into()));
        }
        _ => {}
    }
    if a.graph == Graph::GroupsApart {
        for g in &groups {
            let inside = observe::components(
                shots.len(),
                useful.iter().copied().filter(|&(i, j)| g.contains(&i) && g.contains(&j)),
            );
            if inside.iter().filter(|c| c.iter().any(|i| g.contains(i))).count() != 1 {
                return Err(fail("a group is not joined by its own useful pairs".into()));
            }
        }
    }
    let link = match &a.link {
        None => None,
        Some(rule) => {
            let pairs: Vec<UsefulPair> = counts
                .iter()
                .filter(|(k, c)| cross(**k) && **c > 0)
                .map(|((i, j), c)| UsefulPair { a: labels[*i].clone(), b: labels[*j].clone(), shared: *c })
                .collect();
            let n_useful = pairs.iter().filter(|p| p.shared >= a.min_shared).count();
            let cross_samples: Vec<&Sample> = samples
                .iter()
                .filter(|s| {
                    let g: Vec<u8> = s.seen.iter().map(|o| shots[o.shot].group).collect();
                    g.iter().any(|&x| x != g[0])
                })
                .collect();
            let points: usize = pairs.iter().map(|p| p.shared).sum();
            let on_one_line =
                rule.line.is_some_and(|(b, _, _)| cross_samples.iter().all(|s| s.surface == Surface::Box(b)));
            if n_useful < rule.useful_pairs.0 || n_useful > rule.useful_pairs.1 {
                return Err(fail(format!(
                    "{n_useful} useful pairs across the groups, stated {:?}",
                    rule.useful_pairs
                )));
            }
            if points < rule.points.0 || points > rule.points.1 {
                return Err(fail(format!(
                    "{points} shared points across the groups, stated {:?}",
                    rule.points
                )));
            }
            if rule.line.is_some() && !on_one_line {
                return Err(fail("a shared point across the groups is off the line".into()));
            }
            Some(LinkStatement { pairs, points, on_one_line })
        }
    };
    let observability = match &a.unobservable {
        None => None,
        Some(expected) => {
            let mut chosen: Vec<&Sample> = samples.iter().filter(|s| s.seen.len() >= 2).collect();
            let is_cross =
                |s: &Sample| s.seen.iter().any(|o| shots[o.shot].group != shots[s.seen[0].shot].group);
            chosen.sort_by_key(|s| !is_cross(s));
            let n_cross = chosen.iter().filter(|s| is_cross(s)).count().min(OBSERVABILITY_POINTS / 4);
            let rest: Vec<&Sample> = chosen.iter().filter(|s| !is_cross(s)).copied().collect();
            let stride = (rest.len() / (OBSERVABILITY_POINTS - n_cross).max(1)).max(1);
            let picked: Vec<&Sample> = chosen
                .iter()
                .filter(|s| is_cross(s))
                .take(n_cross)
                .copied()
                .chain(rest.iter().step_by(stride).take(OBSERVABILITY_POINTS - n_cross).copied())
                .collect();
            let points: Vec<Vector3<f64>> = picked
                .iter()
                .map(|s| match (a.link.and_then(|l| l.line), s.surface) {
                    (Some((b, p, q)), Surface::Box(k)) if k == b => {
                        let d = (q - p).normalize();
                        p + d * (s.point - p).dot(&d)
                    }
                    _ => s.point,
                })
                .collect();
            let observations: Vec<(usize, usize)> = picked
                .iter()
                .enumerate()
                .flat_map(|(k, s)| s.seen.iter().map(move |o| (o.shot, k)))
                .collect();
            let link_shots: Vec<usize> = if n_groups > 1 { groups[1].clone() } else { Vec::new() };
            let problem = observe::Problem {
                shots,
                points: &points,
                observations: &observations,
                free: &DEFAULT_FREE,
                link: &link_shots,
            };
            let o = observe::observability(&problem).map_err(fail)?;
            let expected: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
            if o.unobservable != expected {
                return Err(fail(format!(
                    "unobservable at the truth: {:?}, stated {:?} ({} null directions, largest null {:.2e}, smallest kept {:.2e})",
                    o.unobservable, expected, o.null_directions, o.largest_null, o.smallest_kept
                )));
            }
            let held = match &a.unobservable_held {
                None => None,
                Some(stated) => {
                    let h =
                        observe::observability(&observe::Problem { free: &[], ..problem }).map_err(fail)?;
                    let stated: Vec<String> = stated.iter().map(|s| s.to_string()).collect();
                    if h.unobservable != stated {
                        return Err(fail(format!(
                            "unobservable with the calibration held: {:?}, stated {:?}",
                            h.unobservable, stated
                        )));
                    }
                    Some(h.unobservable)
                }
            };
            Some(ObservabilityStatement {
                free: DEFAULT_FREE.iter().map(|t| t.name().to_string()).collect(),
                datum: "free network: the seven similarity freedoms removed by inner constraints".into(),
                scaling:
                    "observations whitened with σ = 1 px; each calibration term scaled to its largest image \
                          effect at the image edge, poses and points to unit column norm"
                        .into(),
                unobservable: o.unobservable,
                unobservable_with_calibration_held: held,
                null_directions: o.null_directions,
                largest_null: o.largest_null,
                smallest_kept: o.smallest_kept,
                points: o.points,
                observations: o.observations,
            })
        }
    };
    let full_field = match &a.full_field {
        None => None,
        Some(ff) => Some(full_field(built, &cams, &samples, ff).map_err(fail)?),
    };
    let end = match &a.end {
        None => None,
        Some(rule) => Some(end(rule, shots, &samples, &useful, &labels).map_err(fail)?),
    };
    let components = match &end {
        Some(e) => e.components.clone(),
        None if a.components_by_group => names(&groups, &labels),
        None => names(&[(0..shots.len()).collect()], &labels),
    };
    let start = match spec.start {
        StartRule::Exif => "the true Exif focal tags (rule 1 of plans/fv/sparse.md §5.1); no distortion, the principal \
                            point at the image centre"
            .to_string(),
        StartRule::ExifScaled { factor } => format!(
            "Exif focal tags of {factor} times the true focal length: a start {:+.0} % off; no distortion, the principal \
             point at the image centre",
            (factor - 1.0) * 100.0
        ),
        StartRule::NoMetadata => {
            "no Exif block (as a video frame): the start rule with no metadata; no distortion, the principal point at the \
             image centre"
                .to_string()
        }
    };
    let usable_region = match spec.lens.model {
        parallaxcraft_types::sensor::CameraModelKind::Fisheye => {
            "the valid disc of the fisheye calibration (masks/); outside it the photo is black".to_string()
        }
        _ if built.scene.backdrop.is_some() => "the photo without the moving backdrop (masks/)".to_string(),
        _ => "the whole photo".to_string(),
    };
    Ok(Statement {
        purpose: a.purpose.clone(),
        outcome: a.outcome.clone(),
        start,
        usable_region,
        sampling: format!(
            "a grid of {} columns of rays from every photo; a hit counts for each photo that sees it by the stated \
             equations, inside its valid region, facing it within 84° and not hidden (water and the moving backdrop \
             excluded)",
            a.grid
        ),
        min_shared: a.min_shared,
        groups: names(&groups, &labels),
        components,
        useful_pairs: useful
            .iter()
            .map(|&(i, j)| UsefulPair { a: labels[i].clone(), b: labels[j].clone(), shared: counts[&(i, j)] })
            .collect(),
        observability,
        link,
        full_field,
        end,
        false_connections: a.false_connections.clone(),
        notes: a.notes.clone(),
    })
}

/// The end rules at the truth (plans/fv/sparse.md §5.5 "End"): from every shot oriented and
/// every sample point that two shots or more see, remove the shots that fail the pose-validity
/// rule and then the points left with fewer than two shots, until nothing more is removed.
/// The removed shots and the components that remain must be the authored ones: each group
/// whole, no shot of two groups in one component.
fn end(
    rule: &EndRule,
    shots: &[crate::Shot],
    samples: &[Sample],
    useful: &[(usize, usize)],
    labels: &[String],
) -> Result<EndStatement, String> {
    let n = shots.len();
    let mut kept = vec![true; n];
    let mut removed = Vec::new();
    let live = |kept: &[bool], s: &Sample| s.seen.iter().filter(|o| kept[o.shot]).count() >= 2;
    let before = samples.iter().filter(|s| live(&kept, s)).count();
    loop {
        let mut gone = Vec::new();
        for k in (0..n).filter(|&k| kept[k]) {
            let mut observations = 0;
            let mut cells = 0u16;
            for o in samples.iter().filter(|s| live(&kept, s)).flat_map(|s| &s.seen).filter(|o| o.shot == k) {
                observations += 1;
                let (w, h) = (f64::from(shots[k].width), f64::from(shots[k].height));
                let cx = (((o.pixel[0] + 0.5) / w) * 4.0).floor().clamp(0.0, 3.0) as u16;
                let cy = (((o.pixel[1] + 0.5) / h) * 4.0).floor().clamp(0.0, 3.0) as u16;
                cells |= 1 << (4 * cy + cx);
            }
            let cells = cells.count_ones() as usize;
            let reason = if observations < rule.min_pose_points {
                "too_few_inliers"
            } else if cells < rule.spread_cells {
                "poor_inlier_spread"
            } else {
                continue;
            };
            gone.push(RemovedShot { shot: labels[k].clone(), reason: reason.into(), observations, cells });
        }
        if gone.is_empty() {
            break;
        }
        for g in &gone {
            kept[labels.iter().position(|l| *l == g.shot).unwrap_or(0)] = false;
        }
        removed.extend(gone);
    }
    let points_removed = before - samples.iter().filter(|s| live(&kept, s)).count();
    let stated: Vec<(String, String)> =
        rule.removed.iter().map(|(k, r)| (labels[*k].clone(), (*r).to_string())).collect();
    let found: Vec<(String, String)> = removed.iter().map(|r| (r.shot.clone(), r.reason.clone())).collect();
    if found != stated {
        return Err(format!("the end rules remove {found:?}, stated {stated:?}"));
    }
    let shared = observe::pair_counts(samples, |o| kept[o.shot]);
    let mut components: Vec<Vec<usize>> = observe::components(n, shared.keys().copied())
        .into_iter()
        .filter(|c| c.iter().all(|&k| kept[k]))
        .collect();
    components.sort();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for k in (0..n).filter(|&k| kept[k]) {
        let g = usize::from(shots[k].group);
        if groups.len() <= g {
            groups.resize(g + 1, Vec::new());
        }
        groups[g].push(k);
    }
    groups.retain(|g| !g.is_empty());
    if components != groups {
        return Err(format!(
            "the end rules leave the components {:?}, not one per group",
            names(&components, labels)
        ));
    }
    let without = observe::components(n, useful.iter().copied().filter(|&(i, j)| kept[i] && kept[j]))
        .into_iter()
        .filter(|c| c.iter().all(|&k| kept[k]))
        .collect::<Vec<_>>();
    Ok(EndStatement {
        min_pose_points: rule.min_pose_points,
        spread_cells: rule.spread_cells,
        pair_components: names(&observe::components(n, useful.iter().copied()), labels),
        pair_components_without_removed: names(&without, labels),
        removed,
        points_removed,
        components: names(&components, labels),
    })
}

fn names(groups: &[Vec<usize>], labels: &[String]) -> Vec<Vec<String>> {
    groups.iter().map(|g| g.iter().map(|&i| labels[i].clone()).collect()).collect()
}

/// The region's support at the truth.
fn region(
    built: &Built,
    cams: &[parallaxcraft_camera::Camera],
    r: &RegionSpec,
    outer: f64,
) -> (RegionStatement, Vec<Vec<observe::Seen>>) {
    let points = r.points();
    let seen: Vec<Vec<observe::Seen>> = points
        .iter()
        .map(|p| {
            built
                .shots
                .iter()
                .zip(cams)
                .enumerate()
                .filter_map(|(k, (shot, cam))| {
                    observe::sees(&built.scene, shot, cam, p, &r.normal)
                        .map(|s| observe::Seen { shot: k, ..s })
                })
                .collect()
        })
        .collect();
    let support: Vec<usize> = seen.iter().map(Vec::len).collect();
    let central: Vec<usize> = seen.iter().map(|s| s.iter().filter(|o| o.theta < outer).count()).collect();
    let thetas: Vec<f64> = seen.iter().flatten().map(|o| o.theta.to_degrees()).collect();
    let c = [r.corner, r.corner + r.u, r.corner + r.u + r.v, r.corner + r.v];
    (
        RegionStatement {
            name: r.name.clone(),
            products: r.products.clone(),
            corners: c.iter().map(|p| [p.x, p.y, p.z]).collect(),
            min_support: support.iter().copied().min().unwrap_or(0),
            max_support: support.iter().copied().max().unwrap_or(0),
            min_central_support: central.iter().copied().min().unwrap_or(0),
            min_theta_deg: thetas.iter().copied().fold(f64::INFINITY, f64::min),
            max_theta_deg: thetas.iter().copied().fold(0.0, f64::max),
        },
        seen,
    )
}

/// The faces of the virtual views (`docs/conventions.md`, "Virtual views"): the signed axes of
/// the camera frame.
const FACES: [(&str, usize, f64); 6] =
    [("+z", 2, 1.0), ("+x", 0, 1.0), ("-x", 0, -1.0), ("+y", 1, 1.0), ("-y", 1, -1.0), ("-z", 2, -1.0)];

fn full_field(
    built: &Built,
    cams: &[parallaxcraft_camera::Camera],
    samples: &[Sample],
    ff: &FullFieldSpec,
) -> Result<FullFieldStatement, String> {
    let shots = &built.shots;
    let outer = ff.outer_deg.to_radians();
    let across = |(i, j): &(usize, usize)| {
        let (a, b) = (shots[*i].group, shots[*j].group);
        (a == 0 && b == 1) || (a == 1 && b == 0)
    };
    let all: usize =
        observe::pair_counts(samples, |_| true).iter().filter(|(k, _)| across(k)).map(|(_, c)| c).sum();
    let central: usize = observe::pair_counts(samples, |o| o.theta < outer)
        .iter()
        .filter(|(k, _)| across(k))
        .map(|(_, c)| c)
        .sum();
    if all < ff.min_link_points {
        return Err(format!(
            "the required connection has {all} shared points, stated at least {}",
            ff.min_link_points
        ));
    }
    if central > ff.max_central_link_points {
        return Err(format!(
            "the required connection has {central} shared points in the central field, stated at most {}",
            ff.max_central_link_points
        ));
    }
    let mut required = Vec::new();
    for r in &ff.required {
        let (s, _) = region(built, cams, r, outer);
        if s.min_support < 2 || s.min_central_support >= 2 {
            return Err(format!(
                "region {}: support {} (central {}), stated two physical images or more, fewer than two central",
                r.name, s.min_support, s.min_central_support
            ));
        }
        required.push(s);
    }
    let (confidence_region, seen) = region(built, cams, &ff.confidence_region, outer);
    let below = ff.confidence - 1;
    if confidence_region.min_support != below || confidence_region.max_support != below {
        return Err(format!(
            "the confidence region is seen by {} to {} physical images, stated exactly {below}",
            confidence_region.min_support, confidence_region.max_support
        ));
    }
    // The region's rays in the overlap shot: the two largest components of each ray name two
    // faces; the angle from their boundary plane |a| = |b| is asin(||a| − |b|| / √2).
    let shot = &shots[ff.overlap_shot];
    let mut faces: Option<(usize, usize)> = None;
    let mut worst: f64 = 0.0;
    for (p, s) in ff.confidence_region.points().iter().zip(&seen) {
        if !s.iter().any(|o| o.shot == ff.overlap_shot) {
            return Err("the overlap shot does not see the whole confidence region".into());
        }
        let d = shot.pose.scene_to_camera(p).normalize();
        let mut order: Vec<(f64, usize)> =
            FACES.iter().enumerate().map(|(k, (_, axis, sign))| (d[*axis] * sign, k)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let pair = (order[0].1.min(order[1].1), order[0].1.max(order[1].1));
        if faces.is_some_and(|f| f != pair) {
            return Err("the confidence region spans more than one face boundary".into());
        }
        faces = Some(pair);
        worst = worst.max(((order[0].0 - order[1].0).abs() / 2f64.sqrt()).asin().to_degrees());
    }
    let Some((f0, f1)) = faces else { return Err("no confidence region point".into()) };
    if worst > ff.overlap_deg {
        return Err(format!(
            "the confidence region reaches {worst:.2}° from the face boundary, stated {}",
            ff.overlap_deg
        ));
    }
    let past_90 =
        samples.iter().flat_map(|s| &s.seen).filter(|o| o.theta > std::f64::consts::FRAC_PI_2).count();
    Ok(FullFieldStatement {
        outer_field_deg: ff.outer_deg,
        link_points: all,
        link_points_central: central,
        observations_past_90: past_90,
        required_regions: required,
        confidence_region,
        requested_confidence: ff.confidence,
        overlap_shot: shot.label.clone(),
        overlap_faces: [FACES[f0].0.to_string(), FACES[f1].0.to_string()],
        overlap_max_deg: worst,
    })
}
