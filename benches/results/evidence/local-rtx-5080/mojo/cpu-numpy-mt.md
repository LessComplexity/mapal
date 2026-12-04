ms, median of interleaved runs; each side at its better of 32 / 64 threads (Mojo also pinned where
a leg says so). Ratio = competitor ÷ Mapal (> 1 = Mapal faster), [95 % bootstrap interval], Mann–Whitney p;
a verdict only when the interval excludes 1 and p < 0.05.

| workload | Mapal 32 | Mapal 64 | NumPy 32 | NumPy 64 | Mojo 32 | Mojo 32 pinned | Mojo 64 | NumPy ÷ Mapal | Mojo ÷ Mapal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| matrix multiply 1024² | 0.829 | 0.835 | 0.861 | 1.105 | 0.576 | 0.293 | 0.706 | 1.04× [0.93, 1.10] p=0.715 no clear difference (Mapal 32, NumPy 32 threads) | 0.35× [0.33, 0.37] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 2048² | 4.141 | 3.688 | 4.589 | 5.750 | 4.023 | 2.031 | 3.397 | 1.24× [1.15, 1.48] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.55× [0.54, 0.58] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 4096² | 35.547 | 36.437 | 22.773 | 29.023 | 26.621 | 17.370 | 20.204 | 0.64× [0.63, 0.96] p<0.001 slower (Mapal 32, NumPy 32 threads) | 0.49× [0.48, 0.50] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 512 | 0.394 | 0.444 | 0.474 | 0.453 | 0.205 | 0.141 | 0.781 | 1.15× [1.07, 1.21] p=0.001 faster (Mapal 32, NumPy 64 threads) | 0.36× [0.32, 0.40] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 512 | 0.741 | 0.828 | 0.959 | 0.924 | 0.419 | 0.265 | 1.549 | 1.25× [1.09, 1.40] p<0.001 faster (Mapal 32, NumPy 64 threads) | 0.36× [0.31, 0.39] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 1024 | 1.626 | 1.547 | 1.576 | 1.838 | 1.094 | 0.581 | 1.425 | 1.02× [0.97, 1.05] p=0.134 no clear difference (Mapal 64, NumPy 32 threads) | 0.38× [0.36, 0.39] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 1024 | 3.171 | 3.191 | 3.115 | 3.593 | 2.229 | 1.317 | 2.989 | 0.98× [0.96, 1.06] p=0.443 no clear difference (Mapal 32, NumPy 32 threads) | 0.42× [0.41, 0.44] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 2048 | 8.328 | 7.379 | 10.440 | 8.823 | 8.272 | 4.763 | 6.626 | 1.20× [1.13, 1.25] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.65× [0.63, 0.65] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 2048 | 16.440 | 14.845 | 15.638 | 17.898 | 16.620 | 10.111 | 13.428 | 1.05× [1.03, 1.43] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.68× [0.67, 0.69] p<0.001 slower (Mojo 32 threads, pinned) |
