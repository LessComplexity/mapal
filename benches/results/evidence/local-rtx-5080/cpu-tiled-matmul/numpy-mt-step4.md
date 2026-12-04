ms, median of interleaved runs; each side at its better of 32 / 64 threads (Mojo also pinned where
a leg says so). Ratio = competitor ÷ Mapal (> 1 = Mapal faster), [95 % bootstrap interval], Mann–Whitney p;
a verdict only when the interval excludes 1 and p < 0.05.

| workload | Mapal 32 | Mapal 64 | NumPy 32 | NumPy 64 | Mojo 32 | Mojo 32 pinned | Mojo 64 | NumPy ÷ Mapal | Mojo ÷ Mapal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| matrix multiply 1024² | 0.627 | 0.622 | 0.875 | 0.973 | 0.747 | 0.292 | 0.693 | 1.41× [1.35, 1.48] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.47× [0.45, 0.50] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 2048² | 2.851 | 2.869 | 4.439 | 5.790 | 4.064 | 2.009 | 3.297 | 1.56× [1.49, 1.64] p<0.001 faster (Mapal 32, NumPy 32 threads) | 0.70× [0.69, 0.71] p<0.001 slower (Mojo 32 threads, pinned) |
| matrix multiply 4096² | 20.758 | 22.505 | 22.709 | 27.436 | 26.361 | 17.388 | 19.891 | 1.09× [1.08, 1.10] p<0.001 faster (Mapal 32, NumPy 32 threads) | 0.84× [0.83, 0.84] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 512 | 0.266 | 0.264 | 0.490 | 0.462 | 0.213 | 0.139 | 0.753 | 1.75× [1.65, 1.86] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.53× [0.49, 0.61] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 512 | 0.516 | 0.477 | 0.997 | 0.935 | 0.460 | 0.266 | 1.522 | 1.96× [1.91, 2.21] p<0.001 faster (Mapal 64, NumPy 64 threads) | 0.56× [0.54, 0.58] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 1024 | 1.184 | 1.120 | 1.578 | 1.645 | 1.192 | 0.574 | 1.472 | 1.41× [1.39, 1.46] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.51× [0.51, 0.53] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 1024 | 2.227 | 2.217 | 3.145 | 3.455 | 2.400 | 1.315 | 2.903 | 1.42× [1.40, 1.45] p<0.001 faster (Mapal 64, NumPy 32 threads) | 0.59× [0.59, 0.61] p<0.001 slower (Mojo 32 threads, pinned) |
| 2-layer network, width 2048 | 5.077 | 5.208 | 7.680 | 8.205 | 8.194 | 4.753 | 6.625 | 1.51× [1.49, 1.56] p<0.001 faster (Mapal 32, NumPy 32 threads) | 0.94× [0.92, 0.94] p<0.001 slower (Mojo 32 threads, pinned) |
| 4-layer network, width 2048 | 9.576 | 9.708 | 15.680 | 16.653 | 16.660 | 10.089 | 13.512 | 1.64× [1.62, 1.68] p<0.001 faster (Mapal 32, NumPy 32 threads) | 1.05× [1.05, 1.07] p<0.001 faster (Mojo 32 threads, pinned) |
