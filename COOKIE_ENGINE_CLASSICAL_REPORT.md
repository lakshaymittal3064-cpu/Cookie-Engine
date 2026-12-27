# Cookie Engine — Classical Engine Performance Report

**Version:** v0.11.0  
**Commit:** `932eddb` (master)  
**Date:** 26 December 2026  
**Development phase:** Phase 3, final report (Step 33.6)

## Executive summary
Cookie Engine is an independent, UCI-compatible Python chess engine with classical evaluation and selective search. All four evaluation optimizations are enabled in the saved v0.11.0 checkpoint. The latest version won the internal 24-game championship and scored 11.5/16 against reduced-strength Stockfish 19. These are encouraging preliminary results, not a calibrated Elo rating. No neural network is integrated yet.

## Architecture
- Search: iterative deepening, negamax, alpha-beta, quiescence, transposition table, killer/history ordering, principal variation search, aspiration windows, null move pruning, late move reductions.
- Evaluation: material, piece-square tables, endgame positioning, king safety, mobility, pawn structure.
- Performance: bounded pawn cache, optimized king safety and mobility bitboard calculations, reused piece-map objects.
- Interface: UCI and time management.

## Version comparison
Five positions, fixed depth 4, sequential UCI searches.

| Version | Nodes | Reported search time (s) | Aggregate reported NPS |
|---|---:|---:|---:|
| v0.9.0 | 201226 | 37.494 | 5366 |
| v0.10.0 | 77650 | 19.805 | 3920 |
| v0.11.0 | 80838 | 18.496 | 4370 |

v0.11.0 compared with v0.9.0: 59.83% fewer nodes, 50.67% less reported time, 2.03x speed multiplier. Timing is a single benchmark and varies with CPU conditions.

Five-second searches (starting, regression, match continuation, pawn endgame, Spanish middlegame):
- v0.9.0: 4, 3, 3, 10, 3
- v0.10.0: 5, 4, 4, 13, 3
- v0.11.0: 5, 3, 4, 13, 3

Timed UCI statistics represent the last reported completed depth, not necessarily all work performed.

## Evaluation optimization
Three balanced rounds of the final configuration benchmark, four depth-4 positions per configuration per round.

| Configuration | Median wall time (s) | Median CPU time (s) | Median-time NPS |
|---|---:|---:|---:|
| All optimizations off | 22.247 | 20.828 | 2577 |
| All four on | 15.929 | 15.250 | 3600 |
| Three on (piece map off) | 17.434 | 16.656 | 3289 |

All four on: 1.397x speed, 28.4% wall-time reduction, 26.8% CPU-time reduction. All configurations matched the expected moves, scores and 57,346 nodes. Pawn-cache hit rate in the separate repeated combined benchmark: 92.46% (41,155 hits / 44,511 lookups). Microbenchmarks favoured caching, king safety and mobility; piece-map microbenchmark showed no clear benefit, but all-four configuration won all three final comparison rounds. Performance gains are workload-dependent.

## Internal championship
24 games, four openings, balanced colours, 500 ms per ply, sequential games; no unfinished results.

| Version | Wins | Draws | Losses | Points / 16 |
|---|---:|---:|---:|---:|
| v0.11.0 | 6 | 9 | 1 | 10.5 |
| v0.10.0 | 1 | 12 | 3 | 7 |
| v0.9.0 | 1 | 11 | 4 | 6.5 |

v0.11.0 scored 5/8 vs v0.9.0 and 5.5/8 vs v0.10.0. Overall tournament: 8 decisive games, 16 draws. Repeated games and limited openings reduce independence.

## External benchmark
Stockfish 19, UCI target ratings 1320 and 1520, 500 ms per ply, four openings, balanced colours. Stockfish was an opponent only. All 16 games have recorded results.

| Opponent | Wins | Draws | Losses | Points | Score |
|---|---:|---:|---:|---:|---:|
| Target 1320 | 5 | 2 | 1 | 6/8 | 75% |
| Target 1520 | 5 | 1 | 2 | 5.5/8 | 68.75% |
| Total | 10 | 3 | 3 | 11.5/16 | 71.875% |

As White: 6 wins, 2 draws, 0 losses. As Black: 4 wins, 1 draw, 3 losses. The three losses occurred in games 3 (Italian), 10 (starting position), and 15 (Sicilian). Earlier ten losses against reduced-strength Stockfish were under different time controls, so direct rating gain cannot be inferred.

## Tactical and regression findings
Reference: user-reported Stockfish depth-14 analysis of selected positions. Scores below are from Cookie's side-to-move perspective, in centipawns. These are search estimates rather than exact values.

| Position | Played move | Reference best | Reference best score | Played score | Estimated loss | Cookie depth-4 choice |
|---|---|---|---:|---:|---:|---|
| Game 3, move 20 | Nxc4 | Ne4 | +700 | +670 | 30 | Nxc4 |
| Game 3, move 21 | Nd3 | Qd3 | +644 | -383 | 1027 | Qe4 |
| Game 10, move 23 | Rg1+ | Nb6 | +522 | +27 | 495 | Qh5+ |
| Game 10, move 24 | Rg8 | Qh5+ | +1029 | -657 | 1686 | Qh5+ |
| Game 15, move 16 | Bxc2 | Qd4 | -729 | -915 | 186 | Ne4 |
| Game 15, move 17 | Ne4 | Qd4 | -885 | -1079 | 194 | Qd4 |
| Game 15, move 26 | Qb3 | d5 | mate against in 7 | mate against in 1 | n/a | d5 |
| Original regression | Ng5 | c3 | -83 | -445 | 362 | Ng5 |

Priorities: investigate shallow-search tactical errors, preserve favourable positions, improve defensive decisions, assess repetition and endgame conversion, and retain the original Ng5 position as a held-out evaluation case. Do not infer that evaluation alone caused these errors. At move 26 in game 15, the reference already reported forced mate; Qb3 was not the original cause of the defeat.

Original regression FEN: `r2qkbnr/ppp2ppp/2n1b3/1N6/3p4/5N2/PPPPQPPP/R1B1KB1R w KQkq - 2 7`.

## Validation and limitations
- All four tactical smoke tests passed; the persistent Ng5 regression remains unresolved.
- King safety: 4,816 equivalence comparisons passed.
- Mobility: 4,820 pawn-mask and 4,820 score comparisons passed.
- Piece map: 2,408 map and 2,408 full-evaluation comparisons passed.
- The test positions are not proof of universal correctness. Temperature, CPU frequency, and execution order may influence timing.
- Neither tournament is large enough to establish an official or robust Elo estimate.
- PGN headers and recorded outcomes were rechecked for this report; individual moves were not independently re-analysed by a chess engine here. Tactical reference values are from the supplied terminal output.

## Next phases
1. Step 33.7: preserve benchmark scripts and report in Git; complete Phase 3.
2. Phase 4: design independent training dataset, position representation, search-generated labels, quality checks, game-level train/validation/test split, held-out regression positions. Start with a small pilot before scaling. Keep Stockfish benchmark data out of the training corpus.
3. Phase 5: train Cookie's own neural evaluation network and compare with classical evaluation. Search-derived labels may inherit teacher biases.
4. Phase 6: integrate neural evaluation behind a switch; validate speed, search integrity, and match strength.
5. Phase 7: self-play, outcome-based learning and iterative retraining.
6. Phase 8: further performance and competitive-engine development.

## Evidence records
- `championship_20261226_001944_253905.pgn` (24 games)
- `stockfish_benchmark_20261226_004621_003537.pgn` (16 games)
- Terminal outputs from `test_final_configuration.py`, `test_all_optimizations.py`, `test_version_comparison.py`, `test_tactics.py`, `analyse_weaknesses.py`, and Git checkpoint verification.
