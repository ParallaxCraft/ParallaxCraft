# Wu, Kobbelt, Fast mesh decimation by multiple-choice techniques (VMV 2002)

- **DOI:** none · **Link:** https://graphics.rwth-aachen.de/publication/03121 · **Open copy:** https://www.graphics.rwth-aachen.de/media/papers/mcd_vmv021.pdf
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 (the C9 method `parallel`: why an approximate order keeps the quality) · **Reference facts:** none
- **Reference code:** none known

## What it does

Replaces the global priority queue of greedy decimation by a small random sample of candidate
collapses per step (about eight), of which the cheapest is applied. Because most collapses are far
apart and do not affect each other, the exact global order matters only between neighbours; the
expected quality stays that of greedy quadric decimation while the queue and its updates go away,
about 2.5 times faster on the CPU.

## What we take

The argument, not the random sample: the parallel C9 method also gives up the single global order
and keeps the order only within each neighbourhood (an edge collapses when it is the cheapest of
its neighbourhood), and restricts each round to the cheapest share of the candidates. Our choice is
deterministic (D24), where the paper's is random.

_Short note._
