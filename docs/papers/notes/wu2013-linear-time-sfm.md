# Wu, Towards linear-time incremental structure from motion (3DV 2013)

- **DOI:** 10.1109/3DV.2013.25 · **Link:** https://doi.org/10.1109/3DV.2013.25 · **Open copy:** https://grail.cs.washington.edu/wp-content/uploads/2015/08/wu2013tli.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (incremental engine), `plans/fv/platform.md` §3.10 (orientation) · **Reference facts:** ID-020
- **Reference code:** VisualSFM is closed-source freeware; no source: **Paper only** in effect.

## What it does

Makes incremental SfM cost grow close to linearly with the number of images by adjusting rarely and locally, and
by re-triangulating to correct drift without explicit loop closing.

## Method

1. Add cameras to the model in batches by resection against existing points.
2. Run a full bundle adjustment only when the model has grown by a fixed ratio since the last one, so the number of full adjustments is logarithmic in size and the total cost is linear in expectation (the paper gives the ratio; our memory says a few percent, to be checked).
3. In between, run local adjustment of the newest cameras and the points they see, other parameters fixed.
4. Re-triangulation: tracks that were rejected earlier because the cameras then had large errors are triangulated again when the model has grown, which closes drift by reconnecting tracks.
5. Filter by reprojection error between adjustments; use the preconditioned CG solver of Wu et al. 2011 for the full steps.

## What we take

The schedule: local adjustment while growing, global adjustment only at growth steps (plan §5.5, ID-020, "ALREADY PLANNED"); and the re-triangulation step ("triangulate again"). The reference app adjusts after every batch of up to 5 cameras and runs 5 filter rounds (ID-020); we take the fewer adjustments.

## Pitfalls

The growth ratio is a tuning value; the plan decides it by measurement, not from this paper. Local adjustment alone can let a gauge drift; the full steps correct it.
