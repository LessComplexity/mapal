ms, median of interleaved runs; each side at its better of 32 / 64 threads (Mojo also pinned where
a leg says so). Ratio = competitor ÷ Mapal (> 1 = Mapal faster), [95 % bootstrap interval], Mann–Whitney p;
a verdict only when the interval excludes 1 and p < 0.05.

| workload | Mapal 32 | Mapal 64 | NumPy 32 | NumPy 64 | Mojo 32 | Mojo 32 pinned | Mojo 64 | NumPy ÷ Mapal | Mojo ÷ Mapal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| matrix multiply 1024² | 0.665 | 0.653 | 0.865 | 1.099 | 0.588 | 0.289 | 0.723 | 1.32× [1.19, 1.37] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.44× [0.42, 0.45] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 2048² | 2.889 | 2.836 | 5.424 | 5.635 | 4.084 | 2.005 | 3.283 | 1.91× [1.59, 2.00] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.71× [0.70, 0.72] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 4096² | 20.705 | 22.665 | 22.742 | 27.634 | 26.454 | 17.467 | 20.873 | 1.10× [1.07, 1.19] p<0.001 faster (Mapal 32, NumPy 32 threads) | 0.84× [0.83, 0.85] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 512 | 0.273 | 0.258 | 0.483 | 0.470 | 0.213 | 0.151 | 0.769 | 1.82× [1.76, 2.01] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.59× [0.52, 0.62] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 512 | 0.478 | 0.472 | 0.989 | 0.944 | 0.411 | 0.270 | 1.572 | 2.00× [1.89, 2.23] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.57× [0.55, 0.59] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 1024 | 1.228 | 1.177 | 1.583 | 1.825 | 1.074 | 0.580 | 1.434 | 1.35× [1.28, 1.46] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.49× [0.47, 0.52] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 1024 | 2.362 | 2.343 | 3.109 | 3.464 | 2.169 | 1.315 | 2.890 | 1.33× [1.28, 1.36] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.56× [0.54, 0.57] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 2048 | 5.192 | 5.116 | 10.518 | 8.539 | 8.280 | 4.778 | 6.644 | 1.67× [1.55, 1.79] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.93× [0.92, 0.94] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 2048 | 9.657 | 9.680 | 15.806 | 17.730 | 16.290 | 10.108 | 13.347 | 1.64× [1.60, 2.08] p<0.001 faster (Mapal 32, NumPy 32 threads) | 1.05× [1.03, 1.05] p<0.001 faster (Mojo 32 threads, pinned) |
