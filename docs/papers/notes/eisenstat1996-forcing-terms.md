# Eisenstat, Walker, Choosing the forcing terms in an inexact Newton method (SIAM Journal on Scientific Computing 1996)

- **DOI:** 10.1137/0917003 · **Link:** https://doi.org/10.1137/0917003 · **Open copy:** none
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.6 "The large problem" (the relative-residual target of the PCG solves), bead pxc-773z · **Reference facts:** none
- **Reference code:** none known

## What it does

`dembo1982-inexact-newton` says which forcing terms η_k keep an inexact Newton method convergent; this paper gives rules that pick η_k from quantities the solver already has, so that the linear solves are loose far from the solution (where a precise step is wasted: "oversolving") and tight near it (where precision buys superlinear convergence).

## Method

Two choices, each with a safeguard that stops η from falling too fast.

1. **From the agreement of the linear model.** η_k = | ‖F(x_k)‖ − ‖F(x_{k−1}) + F′(x_{k−1}) s_{k−1}‖ | / ‖F(x_{k−1})‖: the forcing term is small when the last linear model predicted the new residual well. Safeguard: if η_{k−1}^φ > 0.1 with φ = (1 + √5)/2, use max(η_k, η_{k−1}^φ).
2. **From the residual reduction.** η_k = γ (‖F(x_k)‖ / ‖F(x_{k−1})‖)^α with γ in (0, 1] and α in (1, 2]. Safeguard: if γ η_{k−1}^α > 0.1, use max(η_k, γ η_{k−1}^α). Common values: γ = 0.9, α = 2, start η_0 = 0.5, and a cap η_max = 0.9.
3. Both keep η_k in [0, η_max]; a floor near the final tolerance avoids solving the last system far beyond what the outer test needs.

Choice 2 with α = 2 gives a convergence order of 2 over two steps; choice 1 gives the order φ over one.

## What we take

A candidate for the forcing rule of the large-problem solver (pxc-773z), against the constant 0.1 of `agarwal2010-bundle-adjustment-large`. What we would do better than a plain adoption:

- In LM the step is damped, so the model's prediction error has two sources: the truncation of the inner solve and the damping. Choice 1 mixes them; choice 2 uses only gradient norms and is the safer one under damping. Measure both on the corridor and the looped block; count Schur products, not outer steps, since a product is the unit of cost.
- A rejected LM step must not feed the rule: keep η of the last accepted step and raise the damping, or the rule tightens on a step that failed for another reason.
- The rule's state (η_{k−1} and the two norms) belongs to the segment state, or an equal restart cannot repeat the run (sparse §5.6: every value that the method needs to continue).

## Pitfalls

- The rules are tuned for F = 0 problems; for least squares F is the gradient, whose norm does not fall monotonically under LM. Use the norm at the last accepted iterate.
- With a robust loss the gradient is that of the reweighted problem; a change of weights between steps changes ‖F‖ without any progress and can loosen η wrongly.

_No open copy was read for this note: the DOI and title were checked at Crossref. The formulas and constants are the paper's two published choices as they are commonly stated; check them against the paper before coding._
