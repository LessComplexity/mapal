ms, median of interleaved runs; each side at its better of 32 / 64 threads (Mojo also pinned where
a leg says so). Ratio = competitor ÷ Mapal (> 1 = Mapal faster), [95 % bootstrap interval], Mann–Whitney p;
a verdict only when the interval excludes 1 and p < 0.05.

| workload | Mapal 32 | Mapal 64 | NumPy 32 | NumPy 64 | Mojo 32 | Mojo 32 pinned | Mojo 64 | NumPy ÷ Mapal | Mojo ÷ Mapal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| matrix multiply 1024² | 0.695 | 0.643 | 0.881 | 0.977 | 0.544 | 0.289 | 0.708 | 1.37× [1.28, 1.40] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.45× [0.42, 0.46] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 2048² | 3.052 | 2.952 | 4.419 | 5.306 | 4.057 | 2.011 | 3.366 | 1.50× [1.46, 1.62] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.68× [0.68, 0.69] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 4096² | 21.296 | 21.358 | 22.582 | 25.683 | 25.403 | 17.333 | 20.027 | 1.06× [1.05, 1.08] p<0.001 faster (Mapal 32, NumPy 32 threads) | 0.81× [0.81, 0.82] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 512 | 0.338 | 0.331 | 0.470 | 0.455 | 0.251 | 0.153 | 0.750 | 1.38× [1.30, 1.43] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.46× [0.43, 0.49] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 512 | 0.596 | 0.526 | 0.957 | 0.911 | 0.397 | 0.269 | 1.500 | 1.73× [1.55, 1.87] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.51× [0.46, 0.54] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 1024 | 1.288 | 1.230 | 1.536 | 1.625 | 1.062 | 0.584 | 1.470 | 1.25× [1.21, 1.30] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.47× [0.46, 0.49] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 1024 | 2.248 | 2.172 | 3.027 | 3.261 | 2.203 | 1.317 | 3.023 | 1.39× [1.33, 1.41] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.61× [0.58, 0.62] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 2048 | 5.395 | 5.213 | 7.455 | 8.103 | 8.364 | 4.755 | 6.583 | 1.43× [1.40, 1.49] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.91× [0.91, 0.92] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 2048 | 9.940 | 9.773 | 20.955 | 16.840 | 16.721 | 10.071 | 13.396 | 1.72× [1.68, 1.78] p<0.001 faster (Mapal 64, NumPy 64 threads) | 1.03× [1.02, 1.04] p<0.001 faster (Mojo 32 threads, pinned) |
