# Nonogram Solver Portfolio

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/naikkarier/makefun-nonogram-dec2/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/naikkarier/makefun-nonogram-dec2/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun bounty "Build the best nonogram solver, 2 December 2026". It reads the ten puzzles of a set from /input and writes one solution grid per puzzle to /output.

## How it works

Two independent solvers alternate work slices on every puzzle, so a puzzle that stalls one search strategy gets time on the other:

- Solver A: exact line dynamic programming with completion counts, queue propagation, full probing to a fixpoint, and a DFS guided by belief propagation over the line factor graph, with batch branching and Luby restarts over several BP configurations. A probing DFS with line-completion and block branching runs as its fallback phase.
- Solver B: the same line DP core, plus an adaptive root (chunked belief propagation with polarization tracking, PAWS local search from several seeds, and an exact LNS finisher for near-solved grids), an assumption-based CDCL search with clause learning and LBD restarts, batch bisection search, and a probing DFS.

The set allocator solves the smallest puzzles first with modest slices from both solvers, then gives the largest unsolved puzzles alternating slices until the set budget is spent. Every budget is a work counter (line solves), never the clock, so two executions of the same set produce byte-identical output.

## Run

```sh
node main.ts
```

With MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR set, the same program runs against local directories for testing.

## License

MIT. See LICENSE.
