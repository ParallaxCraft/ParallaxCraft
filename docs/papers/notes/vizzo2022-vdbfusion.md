# Vizzo, Guadagnino, Behley, Stachniss, VDBFusion: flexible and efficient TSDF integration of range sensor data (Sensors 2022)

- **DOI:** 10.3390/s22031296 · **Link:** https://doi.org/10.3390/s22031296 · **Open copy:** https://mdpi-res.com/d_attachment/sensors/sensors-22-01296/article_deploy/sensors-22-01296.pdf
- **Areas:** dense, mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (volumetric fusion, option A) · **Reference facts:** none
- **Reference code:** PRBonn/vdbfusion, MIT (checked on GitHub).

## What it does

TSDF integration into an OpenVDB sparse grid, with no bound on the scene size and no hand-tuned hash table, and a study of the weighting and truncation choices. Simple and fast on the CPU.

## Where it would help

A CPU baseline for the sparse-block fusion of §5.11 (our bricks follow `niessner2013-voxel-hashing`); a reference for the weighting and truncation defaults.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
