# Chatterjee, Govindu, Robust relative rotation averaging (IEEE TPAMI 2018)

- **DOI:** 10.1109/TPAMI.2017.2693984 · **Link:** https://doi.org/10.1109/TPAMI.2017.2693984 · **Open copy:** none (the authors' lab copy, ee.iisc.ac.in/cvlab/papers/robustrelrotavg.pdf, returned 404 on 2026-12-13)
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe), whose averaging follows the ICCV 2013 paper of the same authors · **Reference facts:** none
- **Reference code:** the authors' code was offered on their lab pages, which no longer answer; licence unknown. Paper only.

## What it does

The journal form of the ICCV 2013 method (`notes/chatterjee2013-rotation-averaging.md`). Rotation averaging is written as the minimisation of a robust function of the relative rotation residuals in the Lie algebra, all rotations at once; a quasi-Newton step on that cost turns out to be an iteratively reweighted least-squares solve in the tangent space. Within that frame it compares several robust losses and the ℓ1 start, analyses the convergence, and reports large-scale results that are faster and more accurate than the methods of its time.

## Where it would help

It is the fuller reference for the averaging our trial already follows: its loss comparison tells which kernel and scale to try after the ℓ1 step, and its derivation is the check that our tangent-space IRLS weights and steps are right.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
