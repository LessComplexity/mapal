# Evidence Pass — Lean 4 Soundness Fixes, ADR-0055 D5.3 Core, and Adaptive ABBA Harness

Date: 2026-12-07 · Host: local Linux workstation (`Tctl` 36.5–39.8 °C, quiet load, no concurrent builds) ·
Scope: `crates/mapal-place`, `crates/backends/llvm/src/place`, `formal/mapal-place/`, `benches/local/bench_ab.py`.
Shipped emission flag `rules.rs:machine_place` remains `false` and `crates/mapal-rt` is untouched.

---

## 1. Intent (before measuring)

1. **Formal & checker soundness (8 concrete bugs found by Lean 4 audit):**
   - `Machine::check` rejects cache places where `keep.cyclic / instances == 0` (`ZeroKind::KeepPerInstance`).
   - `map::check` aligns Law 5 `could_start` with Law 4 (`d > 0` busy guard, sourced-stay requirement on reads) and supports `CheckMode::{Strict, CacheSoft}`.
   - `Map::then` uses `s0 = self.dur()`, rejects non-input target links (`g.producer(vg).is_some()`), merges all `from == 0` boundary stays at a place, deduplicates aliased-link glues, reuses resident stays at target, guards dead-stay extension with `(C1)` capacity, and handles 0-tick glues.
   - `check_ends` checks move-place and interval-order bounds; `check_goes` enforces full Lean `PMap.Goes` including passthrough `(B2)`.
   - Lean 4 mechanization in `formal/mapal-place/` builds cleanly (4.36.0 core, no Mathlib, 0 `sorry`, standard axioms only) covering all 48 original theorems plus 11 new theorems across `ZeroByte.lean`, `Merge.lean`, and `Periodic.lean`.
2. **ADR-0055 D5.3 core mechanisms:**
   - `Renaming` (`Flow::rename`, `Map::rename`) and `Site::alias_ab` deduplicate shared operand bytes (`evaluate_floor <= evaluate` preserved).
   - Time-aware stay freeing (`PlaceOpts::keep_stays = false`, default) frees dead non-result stays to unlock tight-memory feasibility where legacy never-freeing fails; stop-at-earliest-reached-hop trims wasted moves without stalling independent input transfers; post-pass `Map::tighten` restores Law 5 (`0` `Needless` violations) without growing span.
   - `eval_map` + `place_best` price contention and soft-cache overflow across candidate seeds and never regress makespan/cost relative to legacy `place`.
   - `PeriodicMap` (`unfold(n)`) pipelines loop trips at initiation interval `ii < body_span`, strictly beating sequential `β^n` (`n · body_span`) with zero Law 1/4 violations; `schedule_to_map` bridges ADR-0050 `Schedule` to valid ADR-0055 `Map` + `PeriodicMap` across real GPU profiles.
3. **Shipped binary non-regression (Stage 0 gate):**
   - Because `machine_place: false` and no emission pass reads `mapal-place::map`, shipped host `.ll` and device `.ll` texts remain byte-identical and deterministic (`IDENTICAL_NULL`).
4. **Statistical benchmark rigor (`benches/local/bench_ab.py`):**
   - Replace arbitrary fixed-`X`-run medians with a 5-stage protocol: Stage 0 digest short-circuit, Stage 1 ABBA pairing + Spearman/split-half/order/IQR stationarity guards, Stage 2 distribution-free Kim–DeMets alpha-spent group-sequential Wilcoxon + exact Hodges–Lehmann CI + TOST ROPE + analytical `N_req`, Stage 3 BH-FDR (`q_BH`) + Holm–Bonferroni (`p_Holm`), Stage 4 mechanism coupling.

---

## 2. Realized

### 2.1 Verification & Mechanization

| Check | Result |
| --- | --- |
| Lean 4 (`lake -d formal/mapal-place build`) | **PASS** — 32 build jobs, 0 errors, 0 warnings, 0 `sorry` |
| Lean 4 axiom audit (`Check.lean`) | **PASS** — 59/59 theorems (48 original + 11 new: `ZeroByte`, `Merge`, `Periodic`) use only `[propext, Classical.choice, Quot.sound]` |
| `cargo test --release -p mapal-place` | **PASS** — 141/141 tests (`lib` 4, `borrow` 1, `graph` 25, `graph_props` 7, `laws` 88 in 0.23s, `pipeline` 4, `props` 7, `search` 5) |
| `mapal-backend-llvm` bridge tests | **PASS** — `map_bridge` 9/9 (all families + examples on every CPU/GPU profile), `place_expand` 1/1 (5 GPU profiles) |
| `paper.tex` structural check | **PASS** — balanced braces/environments, 39 labels, 35 `\ref`s (0 missing), 4 `\cite`s (0 missing); note `pdflatex`/`tectonic` unavailable locally so TeX typesetting is not run |

### 2.2 Monte Carlo Calibration of `benches/local/bench_ab.py --self-test`

| Calibration test | Observed | Target |
| --- | --- | --- |
| Sequential null Type I error (contaminated heavy-tail + clock drift, `rope=0`, 4 looks) | **10/300 = 0.033** | `<= 0.05` |
| TOST equivalence under true null (`sigma=0.008`, `rope=±2%`) | **150/150 = 1.000** (mean `N = 16.0`, 0 false diffs) | `>= 0.85`, early stop |
| Power at `+4%` speedup (`sigma=0.015`, `rope=±1.5%`) | **150/150 = 1.000** (mean `N = 16.0`) | `>= 0.90`, early stop |
| Borderline `+2.8%` speedup (`sigma=0.025`, `rope=±1.5%`) | **80/80 = 1.000** (mean `N = 33.0`, range `16..64`) | multi-look exercise |
| High-variance null (`sigma=0.10`, `rope=±1.5%`) | **`INCONCLUSIVE`** at `N = 120`, analytical `N_req = 1260` | reports `N_req` |
| Injected linear drift (`+1.5%/pair`) | **100/100 = 1.000** flagged `DISTURBED` | `>= 0.95` |
| Stage 0 identical digest & exact BH-FDR / Holm–Bonferroni | **PASS** (`N = 0`, exact to `1e-12`) | exact |

### 2.3 Multi-Workload Placement Matrix (`place_bench --report`, 15 real programs × 2 architectures = 30 cases)

All 30 cases passed `check` (0 hard Law 1/4 violations), `check_ends` (0 violations), and `best_law5 == 0` (0 Law 5 `Needless` violations after `tighten`).

| Family | Program | Machine | Ops / Vals | Legacy `eval_ns` (moves) | New `eval_ns` (moves) | `place_best` `eval_ns` (moves) | Speedup (`best` vs `legacy`) | Tight-mem (`leg` → `new`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| gemm | `matmul128` | `native` | 10 / 11 | 232,604.0 (1) | 232,604.0 (1) | **232,387.0 (0)** | 1.001× | ok → ok |
| gemm | `matmul128` | `rtx-5080` | 10 / 11 | 22,236.3 (0) | 22,236.3 (0) | 22,236.3 (0) | 1.000× | ok → ok |
| gemm | `mm_128x1024x1024` | `native` | 10 / 11 | 14,765,747.1 (0) | 14,765,747.1 (0) | 14,765,747.1 (0) | 1.000× | ok → ok |
| gemm | `mm_128x1024x1024` | `rtx-5080` | 10 / 11 | 1,417,833.2 (0) | 1,417,833.2 (0) | 1,417,833.2 (0) | 1.000× | ok → ok |
| mlp | `deep_rmlp256x512_128` | `native` | 25 / 26 | 4,615,772.3 (7) | 4,615,772.3 (11) | 4,615,772.3 (11) | 1.000× | **FAIL → PASS** |
| mlp | `deep_rmlp256x512_128` | `rtx-5080` | 25 / 26 | 443,214.7 (0) | 443,214.7 (0) | 443,214.7 (0) | 1.000× | **FAIL → PASS** |
| attn | `softmax` | `native` | 8 / 10 | 0.7 (0) | 0.7 (0) | 0.7 (0) | 1.000× | ok → ok |
| attn | `softmax` | `rtx-5080` | 8 / 10 | 2,103.3 (3) | **1,634.9 (1)** | **1,634.9 (1)** | **1.287×** | ok → ok |
| attn | `llama` | `native` | 502 / 1138 | 63,817,479,072.1 (94) | 63,817,479,072.1 (94) | 63,817,479,072.1 (94) | 1.000× | fail → fail |
| attn | `llama` | `rtx-5080` | 502 / 1138 | 6,127,844,184.9 (0) | **6,127,813,275.8 (0)** | **6,127,813,275.8 (0)** | 1.000× | fail → fail |
| decode | `decode_1024_256` | `native` | 16 / 17 | 15,173,792,983.7 (4) | 15,173,792,983.7 (4) | 15,173,792,983.7 (4) | 1.000× | ok → ok |
| decode | `decode_1024_256` | `rtx-5080` | 16 / 17 | 1,457,014,330.7 (0) | 1,457,014,330.7 (0) | 1,457,014,330.7 (0) | 1.000× | ok → ok |
| window | `fir` | `native` | 5 / 9 | 26.2 (5) | 26.2 (5) | **20.7 (3)** | **1.268×** | **FAIL → PASS** |
| window | `fir` | `rtx-5080` | 5 / 9 | 5,372.5 (13) | **1,963.5 (5)** | **1,963.5 (5)** | **2.736×** | **FAIL → PASS** |
| window | `sepia` | `native` | 27 / 30 | 31.8 (25) | **26.2 (25)** | **20.8 (9)** | **1.530×** | **FAIL → PASS** |
| window | `sepia` | `rtx-5080` | 27 / 30 | 2,102.6 (12) | **1,962.4 (6)** | **1,962.4 (6)** | **1.071×** | **FAIL → PASS** |
| fanout | `fanout` | `native` / `rtx-5080` | 3 / 4 | 0.0 / 0.0 (0) | 0.0 / 0.0 (0) | 0.0 / 0.0 (0) | 1.000× | ok → ok |
| chain | `pipeline` | `native` / `rtx-5080` | 3 / 4 | 0.0 / 0.0 (0) | 0.0 / 0.0 (0) | 0.0 / 0.0 (0) | 1.000× | ok → ok |
| chain | `chain_256` | `native` | 14 / 15 | 3,691,057.3 (2) | 3,691,057.3 (2) | 3,691,057.3 (2) | 1.000× | **FAIL → PASS** |
| chain | `chain_256` | `rtx-5080` | 14 / 15 | 354,224.8 (0) | 354,224.8 (0) | 354,224.8 (0) | 1.000× | **FAIL → PASS** |
| cell | `cell_16x512x256` | `native` | 14 / 15 | 238,725.9 (2) | **238,725.9 (0)** | **238,725.9 (0)** | 1.000× | ok → ok |
| cell | `cell_16x512x256` | `rtx-5080` | 14 / 15 | 22,922.9 (0) | 22,922.9 (0) | 22,922.9 (0) | 1.000× | ok → ok |
| loop | `matmul4_loop` | `native` | 8 / 14 | 26.2 (5) | 26.2 (5) | **20.7 (3)** | **1.268×** | ok → ok |
| loop | `matmul4_loop` | `rtx-5080` | 8 / 14 | 7,008.1 (19) | **1,964.8 (7)** | **1,964.8 (7)** | **3.567×** | ok → ok |
| loop | `loop_mm_1024_8` | `native` | 8 / 14 | 26.2 (5) | 26.2 (5) | **20.7 (3)** | **1.268×** | ok → ok |
| loop | `loop_mm_1024_8` | `rtx-5080` | 8 / 14 | 181,718.0 (17) | **169,734.4 (7)** | **169,734.4 (7)** | **1.071×** | ok → ok |
| reduce | `sum_to_n` | `native` / `rtx-5080` | 3 / 4 | 0.0 / 0.0 (0) | 0.0 / 0.0 (0) | 0.0 / 0.0 (0) | 1.000× | ok → ok |

Summary: **30/30 valid, 0 regressions**, **11 strict wins for `place_best`** (up to **3.567×** lower makespan and **3.0×** fewer moves), tight-memory feasibility improved from **20/30 → 28/30** (+8 real programs unlocked). (`llama` fails the synthetic 1.25× single-op cap because its concurrent live set across 1,138 values exceeds 1.25× the largest single op.)

### 2.4 `PeriodicMap` vs Sequential `β^16` (`schedule_to_map` across 5 GPU profiles)

GEMM `1024 × 1024 × 512` (`bf16` inputs, `128 × 128 × 32` tile, `depth = 2`, `per_unit = 2`), verified with `CheckMode::CacheSoft` (`0` violations on every profile):

| Profile | `per_unit` | `body_span` | `ii` | `seq16_span` | `pipe16_span` | Span / `eval_ns` Speedup | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `h100` | 2 | 1,242,807 | 559,648 | 19,884,912 | 9,637,527 | **2.063×** | 0 |
| `a100` | 2 | 2,269,778 | 1,482,441 | 36,316,448 | 24,506,393 | **1.482×** | 0 |
| `rtx-5080` | 2 | 2,039,499 | 1,423,126 | 32,631,984 | 23,386,389 | **1.395×** | 0 |
| `rtx-4090` | 2 | 2,220,475 | 1,608,242 | 35,527,600 | 26,344,105 | **1.349×** | 0 |
| `rtx-3090` | 2 | 5,271,031 | 4,553,478 | 84,336,496 | 73,573,201 | **1.146×** | 0 |

### 2.5 Quiet-Machine Adaptive ABBA Compile-Time Benchmark (`benches/local/bench_ab.py`)

`rope = ±2%`, `looks = (16, 32, 64, 120)` (`rho = 1.5`), `alpha = 0.05`, `Tctl` 36.5 → 39.8 °C, 0 `DISTURBED` alarms. Ratio `> 1` means candidate is faster than legacy at compile time.

#### Arm A (`legacy`, `keep_stays = true`) vs Arm B (`new`, `keep_stays = false` + `tighten`)

| Workload | Verdict | Ratio & Sequential CI | `N` | `p_two` | `q_BH` | `p_Holm` | Legacy / New (batch ms) | Per-call New |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `matmul128/native` | `FASTER` | **1.190×** `[1.172, 1.211]` | 16 | `3.05e-5` | `6.27e-4` | `5.02e-3` | 44.90 / 37.66 | 0.094 ms |
| `deep_rmlp/native` | `FASTER` | **1.621×** `[1.592, 1.647]` | 16 | `3.05e-5` | `6.27e-4` | `5.02e-3` | 84.75 / 52.18 | 0.348 ms |
| `softmax/rtx-5080` | `FASTER` | **2.647×** `[2.600, 2.693]` | 16 | `3.05e-5` | `6.27e-4` | `5.02e-3` | 38.31 / 14.57 | 0.036 ms |
| `chain_256/native` | `FASTER` | **1.329×** `[1.303, 1.351]` | 16 | `3.05e-5` | `6.27e-4` | `5.02e-3` | 52.94 / 39.83 | 0.159 ms |
| `fir/rtx-5080` | `SLOWER` | **0.723×** `[0.692, 0.736]` | 16 | `3.05e-5` | `6.27e-4` | `5.02e-3` | 45.91 / 63.57 | 0.159 ms |
| `loop_mm_1024_8/rtx-5080` | `SLOWER` | **0.796×** `[0.784, 0.804]` | 16 | `3.05e-5` | `6.27e-4` | `5.02e-3` | 66.08 / 83.18 | 0.277 ms |
| `sepia/rtx-5080` | `SLOWER` | **0.540×** `[0.533, 0.546]` | 16 | `3.05e-5` | `6.27e-4` | `5.02e-3` | 114.61 / 213.00 | 1.775 ms |
| `sepia/native` | `SLOWER` | **0.385×** `[0.382, 0.389]` | 16 | `3.05e-5` | `6.27e-4` | `5.02e-3` | 153.50 / 398.79 | 3.323 ms |

#### Arm A (`legacy`) vs Arm C (`place_best`, 9 candidates + `tighten` + `eval_map`)

| Workload | Verdict | Ratio & Sequential CI | `N` | `q_BH` | `p_Holm` | Per-call `place_best` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `matmul128/native` | `SLOWER` | 0.306× `[0.301, 0.313]` | 16 | `2.44e-4` | `9.77e-4` | 0.370 ms |
| `deep_rmlp/native` | `SLOWER` | 0.303× `[0.299, 0.308]` | 16 | `2.44e-4` | `9.77e-4` | 1.906 ms |
| `softmax/rtx-5080` | `SLOWER` | 0.575× `[0.565, 0.589]` | 16 | `2.44e-4` | `9.77e-4` | 0.170 ms |
| `fir/rtx-5080` | `SLOWER` | 0.276× `[0.272, 0.287]` | 16 | `2.44e-4` | `9.77e-4` | 0.422 ms |

### 2.6 Stage 0 Emitted-Text Determinism (`machine_place: false`)

Verified deterministic byte-identical repeat emission across `matmul128`, `softmax`, `fir`, `fanout`, `matmul4_loop` on `generic` CPU and `rtx-5080` GPU (`repeat_identical = true` for every host `.ll` and device `.ll`); `rules.rs`, `emit/`, and `crates/mapal-rt` are untouched by this change.

---

## 3. Explain

1. **Bug caught and fixed by the Evidence Pass (`apply_chain` `from.max(t.front)` stall):**
   - On the initial measurement of `place_bench --report`, `new` showed a **1.9×–2.5× makespan regression** on multi-input GPU programs (`loop_mm_1024_8`: `345,678 ns` vs legacy `181,718 ns`; `sepia`: `5,231 ns` vs `2,103 ns`; `matmul4_loop`: `10,139 ns` vs `7,008 ns`).
   - Root cause: `apply_chain` in `crates/mapal-place/src/map/place_state.rs` initialized `now = from.max(t.front)`. Because the time-aware loop places one op at a time and advances `st.front`, independent inputs already sitting at `HOST` (`from = 0`) were artificially stalled behind an unrelated earlier op's start time, serializing independent H2D transfers.
   - Fix: initialize `now = from` in `!keep_stays` mode (and stop early-breaking the enabled-op scan on `start_t <= st.front`, breaking only on `start_t == 0`). `earliest_room` still enforces `(C1)` across all existing stays, and the post-pass `Map::tighten` restores Law 5 (`0` violations). Immediately turned all four GPU programs from 1.9–2.5× regressions into **1.07×–3.57× wins** (`fir`: `5372 → 1964 ns`, `matmul4_loop`: `7008 → 1965 ns`, `loop_mm_1024_8`: `181.7k → 169.7k ns`, `sepia`: `2103 → 1962 ns`).
2. **Placement quality wins:**
   - **Tight-memory feasibility (+8/30 programs):** closing stays on last use (`free_value`) lets later values reuse freed intervals at the same place instance instead of accumulating monotonically to `span`.
   - **GPU move reduction (2.0×–3.0× fewer moves) & lower makespan:** `move_near` truncates move chains at the earliest hop reached by the target executor (e.g., `HOST → DRAM` instead of pushing unnecessarily into deeper places when `DRAM` is already reached).
   - **CPU `place_best` wins (`sepia` 1.53×, `fir`/`matmul4_loop` 1.27×):** trying the single-worker candidate + seeded shuffles and scoring with `eval_map` eliminates cross-core cache-to-cache transfers on small ops where move latency exceeds parallel speedup.
   - **`PeriodicMap` (1.15×–2.06× across 5 GPUs):** overlapping consecutive `k`-loop trips at initiation interval `ii < body_span` eliminates the sequential `then` barrier of Proposition 6.6; `h100` gains the largest speedup (`2.063×`) because its `wgmma`/TMA compute-to-move overlap gives the lowest `ii / body_span` ratio (`0.45`).
3. **Compile-time trade-off:**
   - `new` is **1.19×–2.65× faster** at compile time on low-move flows (`matmul128`, `deep_rmlp`, `softmax`, `chain_256`) due to shorter chains and the `max_closed` `O(1)` fast-path.
   - `new` is **0.39×–0.80×** on move-heavy multi-stage flows (`sepia` 3.3 ms/call, `fir` 0.16 ms/call) because `move_near` compares all `(near_place × source × truncated/full chain)` paths to deliver the 1.07×–3.57× makespan reductions above.
   - `place_best` explores 9 candidate maps in `0.17–1.9 ms/call` (~3× a single pass, sub-linear in candidate count because seeded workers short-circuit on the first fitting executor).

---

## 4. Breadth

- **Workload families (6):** GEMM (`matmul128`, `mm_128x1024x1024`), MLP (`deep_rmlp256x512_128`), attention/softmax/decode (`softmax`, `llama` 502 ops, `decode_1024_256`), FIR/window (`fir`, `sepia`), fan-out/chains/cells (`fanout`, `pipeline`, `chain_256`, `cell_16x512x256`), loops/reductions (`matmul4_loop`, `loop_mm_1024_8`, `sum_to_n`).
- **Architectures:** `native` CPU + `rtx-5080` GPU (all 30 placement cases), plus `h100`, `a100`, `rtx-4090`, `rtx-3090` (5 GPU profiles for `schedule_to_map` and `PeriodicMap`).

---

## 5. End Check

| Item | Intended | Realized | Status |
| --- | --- | --- | --- |
| 8 Lean-audit soundness bugs | Failing tests first → fixed in `mapal-place` | All 8 reproduced, fixed, tested (`tests/laws/soundness.rs`, `tests/graph.rs`) | **PASS** |
| D1 `Renaming` + `Site::alias_ab` | Valid map lifting + deduped warm/first-touch bytes | Implemented & verified (`map/rename.rs`, `eval.rs`, `site.rs`, `d53.rs`) | **PASS** |
| D2 Time-aware freeing & earliest hop | Flip tight-memory test, cut moves, no makespan regressions | Tight-mem 20/30 → 28/30; 0 regressions; GPU up to 3.57× lower makespan | **PASS** |
| D3 Constructive `Map::tighten` | Restore Law 5 without growing `dur` | Implemented (`map/tighten.rs`), `best_law5 == 0` on all 30 real cases | **PASS** |
| D4 `eval_map` + `place_best` | Price contention & soft-cache misses; beat greedy seed 0 | Implemented (`map/eval.rs`, `map/search.rs`), 11/30 strict wins, 0 regressions | **PASS** |
| D5 `PeriodicMap` + `schedule_to_map` | Pipeline `II < dur`, bridge `Schedule → Map` on real GPUs | 1.15×–2.06× across 5 GPUs, 0 violations under `CacheSoft` | **PASS** |
| Lean 4 mechanization (`formal/mapal-place/`) | 0 `sorry`, standard axioms, +3 new modules | 59/59 theorems clean (`ZeroByte`, `Merge`, `Periodic` + 48 core) | **PASS** |
| Paper, `category-ir.md`, `ADR-0055` | Reflect all formal corrections + mechanization | Updated; `paper.tex` structure checked (TeX typesetting deferred: no `pdflatex`/`tectonic`) | **PASS** |
| Adaptive ABBA harness (`bench_ab.py`) | Valid Type I error, TOST ROPE, drift guard, BH/Holm | Calibrated via Monte Carlo self-test + quiet-machine ABBA run | **PASS** |
