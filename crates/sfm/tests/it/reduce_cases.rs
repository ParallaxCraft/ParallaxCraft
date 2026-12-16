//! Fewer tie points for a large final adjustment (plans/fv/sparse.md §5.6 "Fewer tie points for
//! the large problem"; pxc-1ifc): the adjustment of a reduced set, then the tracks it left out
//! triangulated with the cameras and the calibration held ([`triangulate_after`]).

use parallaxcraft_sfm::{Ctx, Params, adjust_group, triangulate_after};

use super::fitted_errors;
use super::scene::Scene;

/// The deferred tracks come back as published tie points of the held cameras, marked as not
/// solved, at the points the whole adjustment gives them, with a gross error left out of the
/// support; the cameras of the reduced adjustment stay as accurate as those of the whole set.
/// Without it a reduced adjustment would publish half its tie points, or points the outlier
/// rule never judged.
#[test]
fn deferred_tracks_are_triangulated_after_the_adjustment() {
    let s = Scene::ring(8, 400, 21);
    let mut tracks = s.tracks();
    // A gross error on one observation of a deferred track (odd ids are deferred).
    let bad = tracks.iter().position(|t| t.id % 2 == 1 && t.obs.len() >= 4).unwrap();
    tracks[bad].obs[1].pixel[0] += 40.0;
    let (bad_id, bad_image) = (tracks[bad].id, tracks[bad].obs[1].image);
    let input = s.input_with(tracks);
    let images: Vec<u32> = (1..=8).collect();
    let params = Params::default();
    let whole = adjust_group(&Ctx::new(&input, &params), &[s.state(&input, &images)]);
    assert!(whole.failure.is_none(), "{:?}", whole.failure);

    let mut reduced_input = input.clone();
    let mut deferred = Vec::new();
    for (ti, t) in reduced_input.tracks.iter_mut().enumerate() {
        if t.id % 2 == 1 {
            t.selected = false;
            deferred.push(ti);
        }
    }
    let mut state = s.state(&input, &images);
    state.points.retain(|k, _| k.0 % 2 == 0);
    let mut reduced = adjust_group(&Ctx::new(&reduced_input, &params), &[state]);
    assert!(reduced.failure.is_none(), "{:?}", reduced.failure);
    let adjusted = reduced.components[0].points.len();
    let record = triangulate_after(&Ctx::new(&input, &params), &mut reduced, &deferred, 37);
    assert_eq!(record.tracks, deferred.len() as u64);

    let points = &reduced.components[0].points;
    assert_eq!(points.len(), adjusted + record.points as usize);
    assert!(points.windows(2).all(|w| w[0].track < w[1].track), "points stay in track order");
    let whole_points = whole.components[0].points.len();
    assert!(points.len() * 100 >= whole_points * 98, "{} of {whole_points}", points.len());
    let after: Vec<_> = points.iter().filter(|p| p.track % 2 == 1).collect();
    assert_eq!(after.len() as u64, record.points);
    assert!(after.iter().all(|p| p.solved.is_empty() && p.support.len() >= 2));
    assert!(points.iter().filter(|p| p.track % 2 == 0).all(|p| !p.solved.is_empty()));
    let with_error = after.iter().find(|p| p.track == bad_id).expect("the track with the error");
    assert!(!with_error.support.contains(&bad_image), "{:?}", with_error.support);

    // A deferred point fits the held cameras as well as an adjusted point fits its solve.
    let median = |mut e: Vec<f64>| {
        e.sort_by(f64::total_cmp);
        e[e.len() / 2]
    };
    let deferred_error = median(after.iter().map(|p| p.max_error_px).collect());
    let adjusted_error = median(points.iter().filter(|p| p.track % 2 == 0).map(|p| p.max_error_px).collect());
    assert!(deferred_error < 1.5 * adjusted_error, "{deferred_error} px against {adjusted_error} px");
    let poses = |r: &parallaxcraft_sfm::GroupResult| {
        r.components[0].images.iter().map(|x| (x.image, x.pose)).collect::<Vec<_>>()
    };
    let (cw, rw) = fitted_errors(&s.poses, &poses(&whole));
    let (cr, rr) = fitted_errors(&s.poses, &poses(&reduced));
    assert!(cr < 2.0 * cw.max(1e-4) && rr < 2.0 * rw.max(0.01), "{cr} {rr} against {cw} {rw}");
}
