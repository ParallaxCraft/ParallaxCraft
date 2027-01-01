//! The GUI entry of C2, match (app subplan §10 row `MVP-Cn`; see `super`): the Process menu
//! item "Match images", its dialog from the C2 parameter schema (the detection size, the feature
//! limit and the tie-point limit, `parallaxcraft_pipeline::workflow`), the preflight pair count, and the
//! product row of `matches` with its usable counts and its limits. The pair selection is "All
//! pairs", the pairs of a file the user gives, a window in capture order, the nearest cameras by
//! position, the most similar images, or the combination of the three (with their neighbours,
//! budget, loop, and the shares of the budget); C2 makes no 3D geometry, so the product has no
//! layer.

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow, Switch};
use parallaxcraft_pipeline::info::{C01, C02};
use parallaxcraft_pipeline::workflow::{
    DETECTION_SIZE, FEATURE_LIMIT, FEATURE_LIMIT_PER_MPX, GUIDED_MATCHING, LOCAL_CONTRAST, MASK_KEYPOINTS,
    MASK_TIE_POINTS, PAIR_BUDGET, PAIR_LOOP, PAIR_NEIGHBOURS, PAIR_RESCUE, PAIR_SELECTION, PAIR_SHARE_ORDER,
    PAIR_SHARE_OUTSIDE_WINDOW, PAIR_SHARE_POSITION, PAIRS_FILE, STATIONARY_FILTER, TIE_POINT_LIMIT,
};

/// The shares of the budget, settings of the combined mode only.
const SHARES: [&str; 3] = [PAIR_SHARE_ORDER, PAIR_SHARE_POSITION, PAIR_SHARE_OUTSIDE_WINDOW];

use super::{ProductUi, StageUi, Values};

/// The usable counts of a product `matches`, in the order the row shows them, with their words.
const COUNTS: &[(&str, &str)] = &[
    ("images", "images"),
    ("images_with_features", "with features"),
    ("locations", "locations"),
    ("keypoints", "key points"),
    ("attempted_pairs", "pairs attempted"),
    ("verified_pairs", "verified"),
    ("unresolved_pairs", "unresolved"),
    ("absent_pairs", "absent"),
    ("rescue_parts", "separate or weakly linked parts looked at again"),
    ("rescue_pairs", "pairs between them"),
    ("rescue_verified", "of them verified"),
    ("verified_matches", "verified matches"),
    ("tracks", "tracks"),
    ("observations", "observations"),
    ("selected_tracks", "selected tracks"),
    ("components", "components"),
    ("weak_cuts", "weak cuts"),
];

fn is(values: &Values, key: &str, word: &str) -> bool {
    values.get(key).is_some_and(|v| v == word)
}

/// Whether the pair selection is a selective mode (`order`, `position`, `similarity`,
/// `combined`).
fn selective(values: &Values) -> bool {
    ["order", "position", "similarity", "combined"].iter().any(|m| is(values, PAIR_SELECTION, m))
}

/// Whether the pair selection has a loop setting (`order`, `combined`).
fn looped(values: &Values) -> bool {
    is(values, PAIR_SELECTION, "order") || is(values, PAIR_SELECTION, "combined")
}

/// Whether the pair selection compares the images (`similarity`, `combined`), which the rescue
/// pass needs.
fn by_similarity(values: &Values) -> bool {
    is(values, PAIR_SELECTION, "similarity") || is(values, PAIR_SELECTION, "combined")
}

/// The rate per megapixel belongs to the automatic feature limit, the pair file to the list, the
/// neighbours and the budget to the selective modes, the rescue to those by similarity, the loop
/// to the order.
pub(crate) fn inert(values: &Values) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    if !is(values, FEATURE_LIMIT, "auto") {
        out.push((FEATURE_LIMIT_PER_MPX, "only for the feature limit \"auto\"".into()));
    }
    if !is(values, PAIR_SELECTION, "list") {
        out.push((PAIRS_FILE, "only for the pair selection \"list\"".into()));
    }
    if !selective(values) {
        for key in [PAIR_NEIGHBOURS, PAIR_BUDGET] {
            out.push((key, "only for a selective pair selection (not \"all\" or \"list\")".into()));
        }
    }
    if !by_similarity(values) {
        out.push((PAIR_RESCUE, "only for the pair selection \"similarity\" or \"combined\"".into()));
    }
    if !looped(values) {
        out.push((PAIR_LOOP, "only for the pair selection \"order\" or \"combined\"".into()));
    }
    if !is(values, PAIR_SELECTION, "combined") {
        for key in SHARES {
            out.push((key, "only for the pair selection \"combined\"".into()));
        }
    }
    out
}

/// The command with every value that has an effect: the rate only with `auto`, the pair file
/// only with `list`, the neighbours and budget only with a selective mode, the rescue only with
/// `similarity` or `combined`, the loop only with
/// `order` or `combined`, the shares only with `combined` (the engine refuses a setting of
/// another choice).
fn command_of(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    let pairs_file = values.get(PAIRS_FILE).filter(|p| !p.is_empty() && is(values, PAIR_SELECTION, "list"));
    Command::ImagesMatch {
        project: project.to_path_buf(),
        size: values.get(DETECTION_SIZE).cloned(),
        feature_limit: values.get(FEATURE_LIMIT).cloned(),
        tie_point_limit: values.get(TIE_POINT_LIMIT).and_then(|v| v.parse().ok()),
        feature_limit_per_mpx: values
            .get(FEATURE_LIMIT_PER_MPX)
            .filter(|_| is(values, FEATURE_LIMIT, "auto"))
            .and_then(|v| v.parse().ok()),
        pair_selection: values.get(PAIR_SELECTION).cloned(),
        pairs_file: pairs_file.map(Into::into),
        pair_neighbours: values
            .get(PAIR_NEIGHBOURS)
            .filter(|_| selective(values))
            .and_then(|v| v.parse().ok()),
        pair_loop: values.get(PAIR_LOOP).filter(|_| looped(values)).cloned(),
        pair_budget: values.get(PAIR_BUDGET).filter(|_| selective(values)).and_then(|v| v.parse().ok()),
        pair_rescue: values.get(PAIR_RESCUE).filter(|_| by_similarity(values)).and_then(|v| v.parse().ok()),
        pair_share_order: share(values, PAIR_SHARE_ORDER),
        pair_share_position: share(values, PAIR_SHARE_POSITION),
        pair_share_outside_window: share(values, PAIR_SHARE_OUTSIDE_WINDOW),
        guided_matching: values.get(GUIDED_MATCHING).and_then(|v| Switch::parse(v)),
        stationary_filter: values.get(STATIONARY_FILTER).and_then(|v| Switch::parse(v)),
        local_contrast: values.get(LOCAL_CONTRAST).and_then(|v| Switch::parse(v)),
        mask_keypoints: values.get(MASK_KEYPOINTS).and_then(|v| Switch::parse(v)),
        mask_tie_points: values.get(MASK_TIE_POINTS).and_then(|v| Switch::parse(v)),
        request_id,
    }
}

/// A share of the budget, sent with `combined` only.
fn share(values: &Values, key: &str) -> Option<u64> {
    values.get(key).filter(|_| is(values, PAIR_SELECTION, "combined")).and_then(|v| v.parse().ok())
}

/// The meaning of the two limits, and the preflight: the pairs that "All pairs" attempts on
/// the eligible images of the current image inventory.
pub(crate) fn notes(values: &Values, products: &[ProductRow]) -> Vec<String> {
    let eligible = products
        .iter()
        .find(|p| p.kind == C01.output && p.current && p.scope == "block")
        .and_then(|p| p.counts.get("eligible_images").copied());
    let neighbours: u64 = values.get(PAIR_NEIGHBOURS).and_then(|v| v.parse().ok()).unwrap_or(48);
    let preflight = match eligible {
        Some(n) if selective(values) => {
            let budget: u64 = values.get(PAIR_BUDGET).and_then(|v| v.parse().ok()).unwrap_or(64);
            let (how, each) = match values.get(PAIR_SELECTION).map(String::as_str) {
                Some("order") => ("by capture order, a window of", neighbours),
                Some("position") => ("by position, the nearest", neighbours),
                Some("similarity") => ("by similarity, the most similar", neighbours),
                _ => ("combined (order, position, similarity), up to", budget),
            };
            format!(
                "Pairs: {how} {each} images each; at most {} of {n} eligible images (all pairs: {}).",
                (n * each).min(pair_count(n)),
                pair_count(n)
            )
        }
        _ if is(values, PAIR_SELECTION, "list") => {
            "Pairs: the pairs of the pair file (one pair of image labels per line), of the eligible images."
                .into()
        }
        Some(n) => format!("Pairs: all pairs, {} of {n} eligible images.", pair_count(n)),
        None => {
            "Pairs: all pairs; the eligible images are not known yet (no current image inventory).".into()
        }
    };
    vec![
        preflight,
        "Detection size: the image size the features are found at (double, full, 1/2, 1/4, 1/8 of the photo side); smaller is faster and a little less accurate."
            .into(),
        "Feature limit: \"auto\" (feature_limit_per_mpx per megapixel, default 1,000; 8,000 to 40,000) or a whole number; 0 keeps all."
            .into(),
        "Tie-point limit: the minimum of tie points per image, kept with a bounded surplus; 0 keeps all."
            .into(),
        "Guided matching: a second matching pass close to each verified pair's geometry. Masks: imported masks act on key points, on tie points, or both."
            .into(),
    ]
}

/// The pairs of "All pairs" on `n` images: the rule of `parallaxcraft_match::pairs::pair_count`,
/// which this layer cannot link (no layer 2 crate in the UI).
fn pair_count(n: u64) -> u64 {
    n * n.saturating_sub(1) / 2
}

/// The row of a product `matches`: its counts, then its limits (the images below the
/// tie-point limit are named by the engine).
fn row(p: &ProductRow) -> String {
    let mut text = format!("Matches (job {})", p.job);
    let counts: Vec<String> =
        COUNTS.iter().filter_map(|(key, words)| p.counts.get(*key).map(|n| format!("{n} {words}"))).collect();
    if !counts.is_empty() {
        text.push_str(&format!("\n{}", counts.join(", ")));
    }
    for limit in &p.limits {
        text.push_str(&format!("\nLimit {limit}"));
    }
    text
}

pub(crate) static MATCH: StageUi = StageUi {
    command: "images.match",
    label: "Match images",
    stage: &C02,
    advanced: &[
        FEATURE_LIMIT_PER_MPX,
        PAIR_BUDGET,
        PAIR_RESCUE,
        PAIR_SHARE_ORDER,
        PAIR_SHARE_POSITION,
        PAIR_SHARE_OUTSIDE_WINDOW,
        GUIDED_MATCHING,
        MASK_KEYPOINTS,
        MASK_TIE_POINTS,
        STATIONARY_FILTER,
        LOCAL_CONTRAST,
    ],
    inert,
    command_of,
    notes,
    product: Some(ProductUi { kind: "matches", label: "Matches", row, layer: None }),
    input: None,
    before: &[],
};

/// The entries of this stage.
pub static ENTRIES: &[StageUi] = &[MATCH];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialog::Dialog;

    fn product(kind: &str, counts: &[(&str, u64)]) -> ProductRow {
        ProductRow {
            header: "ab".repeat(32),
            kind: kind.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "2".into(),
            counts: counts.iter().map(|(k, n)| ((*k).to_string(), *n)).collect(),
            limits: vec!["below_tie_point_limit: 1 images ... (4000): image 3 keeps 812".into()],
            settings: Default::default(),
        }
    }

    /// The dialog runs `images.match` with both limits explicit (the C2 defaults when untouched),
    /// refuses what the C2 rule refuses, and its preflight counts the pairs of the eligible
    /// images.
    #[test]
    fn the_match_dialog_sends_both_limits_and_counts_pairs() {
        let mut d = Dialog::new(&MATCH);
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(&cmd, Ok(Command::ImagesMatch { size: Some(s), feature_limit: Some(f), tie_point_limit: Some(4000), feature_limit_per_mpx: Some(1000), pair_selection: Some(p), pairs_file: None, .. }) if f == "auto" && s == "1/2" && p == "combined"),
            "{cmd:?}"
        );
        // The settings of M1-04 go with their defaults (guided matching and the stationary
        // candidates on, the masks and the local contrast off), and a change reaches the command.
        d.set(MASK_KEYPOINTS, "on");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(&cmd, Ok(Command::ImagesMatch { guided_matching: Some(g), stationary_filter: Some(t), local_contrast: Some(c), mask_keypoints: Some(k), mask_tie_points: Some(m), .. }) if (*g, *t, *c, *k, *m) == (Switch::On, Switch::On, Switch::Off, Switch::On, Switch::Off)),
            "{cmd:?}"
        );
        // A setting of another choice has no effect, says why, and is not sent.
        let pairs = std::path::absolute("/p/pairs.txt").unwrap();
        d.set(PAIRS_FILE, pairs.to_str().unwrap());
        assert!(d.inert().iter().any(|(k, _)| *k == PAIRS_FILE));
        assert!(matches!(
            d.command(Path::new("/p/p"), &[], "r".into()),
            Ok(Command::ImagesMatch { pairs_file: None, .. })
        ));
        d.set(PAIR_SELECTION, "list");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(&cmd, Ok(Command::ImagesMatch { pairs_file: Some(f), .. }) if *f == pairs),
            "{cmd:?}"
        );
        d.set(PAIR_SELECTION, "all");
        d.set(FEATURE_LIMIT, "many");
        assert!(d.command(Path::new("/p/p"), &[], "r".into()).is_err());
        d.set(FEATURE_LIMIT, "0");
        d.set(TIE_POINT_LIMIT, "0");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(d.inert().iter().any(|(k, _)| *k == FEATURE_LIMIT_PER_MPX));
        assert!(
            matches!(&cmd, Ok(Command::ImagesMatch { feature_limit: Some(f), tie_point_limit: Some(0), feature_limit_per_mpx: None, .. }) if f == "0"),
            "{cmd:?}"
        );
        let inventory = product("image_list", &[("eligible_images", 28)]);
        assert!(notes(&d.values, std::slice::from_ref(&inventory))[0].contains("378 of 28"));
        // The default, combined: up to B proposals each; 28 images give all pairs.
        d.set(PAIR_SELECTION, "combined");
        assert!(notes(&d.values, std::slice::from_ref(&inventory))[0].contains("at most 378 of 28"));
        // The order: its neighbours, budget, and loop are sent; the position takes no loop.
        d.set(PAIR_SELECTION, "order");
        d.set(PAIR_NEIGHBOURS, "6");
        d.set(PAIR_LOOP, "closed");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(&cmd, Ok(Command::ImagesMatch { pair_neighbours: Some(6), pair_budget: Some(64), pair_loop: Some(l), .. }) if l == "closed"),
            "{cmd:?}"
        );
        assert!(notes(&d.values, &[inventory])[0].contains("at most 168 of 28"));
        d.set(PAIR_SELECTION, "position");
        assert!(d.inert().iter().any(|(k, _)| *k == PAIR_LOOP));
        assert!(matches!(
            d.command(Path::new("/p/p"), &[], "r".into()),
            Ok(Command::ImagesMatch { pair_loop: None, pair_rescue: None, .. })
        ));
        assert!(notes(&d.values, &[])[0].contains("not known"));
        // Combined: the loop and the shares are sent; with another mode the shares are not.
        d.set(PAIR_SELECTION, "combined");
        d.set(PAIR_SHARE_ORDER, "30");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(
                &cmd,
                Ok(Command::ImagesMatch {
                    pair_loop: Some(_),
                    pair_rescue: Some(64),
                    pair_share_order: Some(30),
                    pair_share_position: Some(25),
                    pair_share_outside_window: Some(25),
                    ..
                })
            ),
            "{cmd:?}"
        );
        d.set(PAIR_SELECTION, "similarity");
        assert!(d.inert().iter().any(|(k, _)| *k == PAIR_SHARE_ORDER));
        assert!(matches!(
            d.command(Path::new("/p/p"), &[], "r".into()),
            Ok(Command::ImagesMatch {
                pair_share_order: None,
                pair_loop: None,
                pair_neighbours: Some(6),
                ..
            })
        ));
    }

    /// The product row shows the usable counts and names the limit.
    #[test]
    fn the_matches_row_has_counts_and_limits() {
        let text = row(&product("matches", &[("verified_pairs", 300), ("selected_tracks", 9000)]));
        assert!(text.contains("300 verified") && text.contains("9000 selected tracks"), "{text}");
        assert!(text.contains("image 3 keeps 812"), "{text}");
    }
}
