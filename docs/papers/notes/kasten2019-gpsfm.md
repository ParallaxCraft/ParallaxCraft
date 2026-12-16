# Kasten, Geifman, Galun, Basri, GPSfM: global projective SFM using algebraic constraints on multi-view fundamental matrices (CVPR 2019)

- **DOI:** 10.1109/CVPR.2019.00338 · **Link:** https://doi.org/10.1109/CVPR.2019.00338 · **Open copy:** https://openaccess.thecvf.com/content_CVPR_2019/papers/Kasten_GPSfM_Global_Projective_SFM_Using_Algebraic_Constraints_on_Multi-View_Fundamental_CVPR_2019_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 (global SfM with unknown intrinsics) · **Reference facts:** none
- **Reference code:** amnonge/GPSFM-code (no licence file seen), so Paper only.

## What it does

Recovers all projective cameras at once from the fundamental matrices of a view graph, by enforcing the algebraic conditions (rank, and for triplets, consistency) that a set of fundamental matrices must satisfy to come from real cameras; a metric upgrade follows. Needs no intrinsics, unlike rotation-averaging pipelines.

## Where it would help

Of interest for image sets whose focal lengths are unknown (no EXIF), as a start for the bundle adjustment of §5.6.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
