# Luhmann, Robson, Kyle, Boehm, Close-Range Photogrammetry and 3D Imaging (de Gruyter, 4th ed. 2023)

- **DOI:** 10.1515/9783111029672 · **Link:** https://doi.org/10.1515/9783111029672 · **Open copy:** none (book)
- **Areas:** general, sparse, georef · **Used by:** `plans/plan.md` (general textbooks), `plans/fv/sparse.md` §5.1 (frame camera model with radial and tangential distortion, ch. 3), `plans/fv/app.md` (photogrammetry terms) · **Reference facts:** none
- **Reference code:** none (a textbook)

## What it does

A textbook on close-range photogrammetry: imaging geometry, camera models and distortion, calibration, bundle adjustment, measuring targets, and 3D imaging methods. It is the plan's main textbook for the frame camera model and for the vocabulary used in the app.

## What we take

- The frame camera model with radial (k1 to k4) and tangential (p1 to p4) distortion and affinity terms, after Brown 1966, 1971 and Fraser 1997, with Luhmann et al. chapter 3 as the textbook source (`plans/fv/sparse.md` §5.1).
- Terms for the app, from photogrammetry textbooks, with Förstner and Wrobel and Kraus (`plans/fv/app.md`).
- Background for adjustment with unknown calibration, accuracy measures, and the geometry of control and check points.

The 4th edition of 2023 is the one the plan cites. The chapter numbers differ between editions, so cite by topic if the edition at hand differs.

## Pitfalls

- Sign and axis conventions for the image coordinate system differ between textbooks and software; fix ours in the plan, and convert on import.
- The distortion parametrisation of the book is a model; a given photogrammetry package may have a different form (and the reference app's own is in the reference facts LC-).
