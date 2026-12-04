# Tasks

## 1. Toolchain

- [x] 1.1 `~/.cache/mapal/venv-mojo`: torch 2.11.0+cu130 + modular 26.7.0 (mojo 1.2.0) + threadpoolctl; Mojo runs on the RTX 5080 (sm_120a)
- [x] 1.2 MAX graph matmul + DLPack round trip with torch; f32 matmul precision found to be TF32 (no opt-out on sm_120)

## 2. GPU legs

- [x] 2.1 `max` / `max-cg` / `max-x3(-cg)` / `max-bf16` / `max-cg-bf16` for the non-LLM rows — `benches/gpu/max_legs.py`, `comp_bench.py` (realized `prec=`, `samples=`)
- [x] 2.2 the same legs for the LLM layer rows — `benches/gpu/max_llm.py` (+ `-np1`: one decode partition; MAX's combine is wrong on `blkdec_b1_l4096` as shipped)
- [x] 2.3 `mojo` / `mojo-cublas` / `mojo-tf32` hand-written GPU programs — `benches/gpu/mojo/`, `mojo_bench.py`, wired into `comp_run.sh` (`MOJO_LEGS`)
- [x] 2.4 kernel capture per leg (CUPTI `ktrace.so`; precision decided from kernels + PTX + Modular's dispatch source)

## 3. CPU legs

- [x] 3.1 `mojo-1t` / `mojo-mt` shapes — `benches/shapes/shapes_mojo.mojo`, `cpu_shapes.sh`, `shapes_summary.py`
- [x] 3.2 Mojo matmul + nn2 / nn4 networks in `cpu_numpy_mt.sh` (`mojo-32`, `mojo-32p`, `mojo-64`) — `benches/matmul/mojo_matmul.mojo`, `benches/nn/nn_mojo.mojo`; `cpu_matmul.sh` (superseded) left at HEAD

## 4. Timed round and report

- [x] 4.1 fresh Mapal bundles at HEAD (bS, bM): `target/mojo-round/{bS,bM}`
- [x] 4.1b `matrix.py`: a comp leg's precision is its printed `prec=`; families `max`, `mojo`; a bf16-storage row keeps its twins' bf16 legs beside its own (the published matrix rebuilds identically: 634 / 634 rows)
- [x] 4.2 one timed GPU session (2026-11-29 01:53–03:51): `PROBE_REPS=30 model_scale_run.sh` over bS then bM with every existing leg, then `comp_run.sh` with the Mojo venv under the same lock; `matrix.py` → `mojo_report.py`
- [x] 4.3 one timed CPU session (03:51–03:56): `CYCLES=31 cpu_shapes.sh`, `CYCLES=21 cpu_numpy_mt.sh`
- [x] 4.4 `benches/results/evidence/local-rtx-5080/mojo.md` + the `mojo/` tables
- [x] 4.4b results page (Data type): https://claude.ai/artifact/PcRtcP4wrNBgiLtaxZbE3S
- [x] 4.4c diagnosis of every loss class (seven investigators + an adversarial verifier: 38 confirmed / 10 plausible / 1 refuted) — `benches/results/evidence/local-rtx-5080/mojo-gaps.md`
- [x] 4.5 raw output archived to a GitHub release (`archive_raw.sh`): `evidence-raw-2026-11-30`, logs only, redacted (the user's go, 2026-12-03)
- [ ] 4.6 archive this change once the user has reviewed / committed
