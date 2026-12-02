# makefun-nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/mlzl1426/makefun-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/mlzl1426/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver for make.fun's nonogram-solver-01 bounty. It answers every
puzzle of a set in one run. The core is belief-propagation-guided search:
each row and column is an automaton factor, BP messages between cells and
line factors (computed by forward-backward DP over the run-length automaton)
give per-cell log-odds, and a depth-first search branches on the most
confident cells first, with complete line solving (automaton DP intersected
to a fixed point) propagating every decision. Search restarts under a second
BP parameter set if the first stalls, and a CDCL-style solver with nogood
learning, minimized conflict reasons, VSIDS branching and Luby restarts is
kept as a fallback. Work is budgeted by operation counters, never by the
clock, so two runs on the same set produce byte-identical output. Puzzles are
solved smallest-first so easy points are banked before the shared budget is
spent on the large grids; a puzzle that exhausts its budget still emits a
format-valid grid built from its best consistent partial assignment.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
