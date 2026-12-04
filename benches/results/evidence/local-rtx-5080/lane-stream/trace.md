# lane-stream CUPTI traces (bundle ab: lanes at the first price; ktrace.cpp, one process an arm, mean µs a launch)

| program / arm | kernel | grid | block | regs | smem | launches | mean µs |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| pt_decode_1024_256 | mapal_tile_184e4ae1e3b24a08 | 4,32,1 | 256,1,1 | 26 | 0 | 1024 | 2.29 |
| pt_decode_1024_256 | mapal_tile_1c5e720849eeb0f4 | 1,128,1 | 256,1,1 | 26 | 0 | 1024 | 1.71 |
| pt_decode_1024_256 | mapal_tile_00f844bc44a53597 | 65,1,1 | 256,1,1 | 28 | 1024 | 1023 | 1.19 |
| pt_decode_1024_256 | mapal_tile_53eab70882a2b462 | 1,1,1 | 256,1,1 | 16 | 0 | 1024 | 0.97 |
| pt_decode_1024_256 | mapal_tile_3dcc5cd6588820ed | 8,32,1 | 128,1,1 | 79 | 6400 | 2 | 10.75 |
| pt_decode_1024_256 | mapal_rt_zero | 256,1,1 | 256,1,1 | 16 | 0 | 2 | 0.94 |
| pt_decode_1024_256.on-f-stream-1x32x1x16x256 | mapal_tile_5fcb145dda64105b | 16,1,1 | 256,1,1 | 138 | 75584 | 1024 | 5.47 |
| pt_decode_1024_256.on-f-stream-1x32x1x16x256 | mapal_tile_64e2f0636bdd0857 | 65,1,1 | 256,1,1 | 28 | 1024 | 1023 | 1.19 |
| pt_decode_1024_256.on-f-stream-1x32x1x16x256 | mapal_tile_53eab70882a2b462 | 1,1,1 | 256,1,1 | 16 | 0 | 1024 | 0.85 |
| pt_decode_1024_256.on-f-stream-1x32x1x16x256 | mapal_tile_3dcc5cd6588820ed | 8,32,1 | 128,1,1 | 79 | 6400 | 2 | 10.99 |
| pt_decode_1024_256.on-f-stream-1x32x1x16x256 | mapal_rt_zero | 256,1,1 | 256,1,1 | 16 | 0 | 2 | 0.96 |
| pt_decode_1024_256.on-f-stream-1x32x1x16x256 | mapal_tile_633e6b012a6028d4 | 1,1,1 | 256,1,1 | 16 | 0 | 1 | 0.70 |
| pt_decode_1024_256.on-f-stream-1x32x1x8x256 | mapal_tile_4057b277180ade74 | 8,1,1 | 256,1,1 | 76 | 75584 | 1024 | 7.73 |
| pt_decode_1024_256.on-f-stream-1x32x1x8x256 | mapal_tile_64e2f0636bdd0857 | 65,1,1 | 256,1,1 | 28 | 1024 | 1023 | 1.19 |
| pt_decode_1024_256.on-f-stream-1x32x1x8x256 | mapal_tile_53eab70882a2b462 | 1,1,1 | 256,1,1 | 16 | 0 | 1024 | 0.85 |
| pt_decode_1024_256.on-f-stream-1x32x1x8x256 | mapal_tile_3dcc5cd6588820ed | 8,32,1 | 128,1,1 | 79 | 6400 | 2 | 10.86 |
| pt_decode_1024_256.on-f-stream-1x32x1x8x256 | mapal_rt_zero | 256,1,1 | 256,1,1 | 16 | 0 | 2 | 0.94 |
| pt_decode_1024_256.on-f-stream-1x32x1x8x256 | mapal_tile_633e6b012a6028d4 | 1,1,1 | 256,1,1 | 16 | 0 | 1 | 0.70 |
| pt_llm_dec_b1_l2048 | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.20 |
| pt_llm_dec_b1_l2048 | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 67.26 |
| pt_llm_dec_b1_l2048 | mapal_tile_e1cc6441cbeb6b86 | 32,1,1 | 256,1,1 | 80 | 38208 | 16 | 51.48 |
| pt_llm_dec_b1_l2048 | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 2.63 |
| pt_llm_dec_b1_l2048 | mapal_tile_bf2f2c408d68a785 | 4,1,1 | 256,1,1 | 20 | 0 | 16 | 1.33 |
| pt_llm_dec_b1_l2048 | mapal_tile_d0150a8a88465584 | 16,1,1 | 256,1,1 | 20 | 0 | 16 | 1.28 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 113.33 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 70.14 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_9cd30fe356bde618 | 16,32,1 | 32,1,1 | 198 | 16896 | 16 | 10.23 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_288692d41a9c3600 | 1,512,1 | 32,1,1 | 142 | 16896 | 16 | 10.04 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 2.62 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_1a90b2286ef5f35a | 32,1,1 | 256,1,1 | 28 | 10240 | 16 | 2.07 |
| pt_llm_dec_b1_l8192_f8w | mapal_tile_94b59a11e124b879 | 32,1,1 | 256,1,1 | 80 | 38208 | 16 | 203.62 |
| pt_llm_dec_b1_l8192_f8w | mapal_tile_07081e9a2c38ede9 | 2,64,1 | 256,1,1 | 40 | 0 | 16 | 29.81 |
| pt_llm_dec_b1_l8192_f8w | mapal_tile_cfb3c1753120305a | 16,16,1 | 256,1,1 | 39 | 0 | 16 | 22.20 |
| pt_llm_dec_b1_l8192_f8w | mapal_tile_bcc13660531e5ec9 | 98320,1,1 | 256,1,1 | 39 | 0 | 1 | 328.99 |
| pt_llm_dec_b1_l8192_f8w | mapal_tile_29b3c96869b43fce | 24,1,1 | 256,1,1 | 39 | 0 | 1 | 288.36 |
| pt_llm_dec_b1_l8192_f8w | mapal_tile_c839aae2bc88ce2b | 65536,1,1 | 256,1,1 | 17 | 0 | 1 | 69.76 |
| pt_llm_dec_b1_l8192_f8w.off-lane-stream | mapal_tile_cf1c3186d31bf789 | 64,16,1 | 32,1,1 | 255 | 16896 | 16 | 40.54 |
| pt_llm_dec_b1_l8192_f8w.off-lane-stream | mapal_tile_0eba295336881382 | 1,1024,1 | 32,1,1 | 199 | 16896 | 16 | 40.44 |
| pt_llm_dec_b1_l8192_f8w.off-lane-stream | mapal_tile_07081e9a2c38ede9 | 2,64,1 | 256,1,1 | 40 | 0 | 16 | 30.95 |
| pt_llm_dec_b1_l8192_f8w.off-lane-stream | mapal_tile_cfb3c1753120305a | 16,16,1 | 256,1,1 | 39 | 0 | 16 | 22.25 |
| pt_llm_dec_b1_l8192_f8w.off-lane-stream | mapal_tile_bcc13660531e5ec9 | 98320,1,1 | 256,1,1 | 39 | 0 | 1 | 293.19 |
| pt_llm_dec_b1_l8192_f8w.off-lane-stream | mapal_tile_29b3c96869b43fce | 24,1,1 | 256,1,1 | 39 | 0 | 1 | 291.55 |

Bundle ab4 (the refined per-SM rate: the b1 rows' lanes at `b1xkb32:rt1g32t256:ln8:cp:s4`, 128 blocks; their OFF arm the row groups' `b4xkb32:rt1g32t128:cp:s8` under split-skip, 64 blocks):

| program / arm | kernel | grid | block | regs | smem | launches | mean µs |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| pt_llm_dec_b1_l2048 | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.41 |
| pt_llm_dec_b1_l2048 | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 71.64 |
| pt_llm_dec_b1_l2048 | mapal_tile_37fbc163f08ea423 | 128,1,1 | 256,1,1 | 86 | 38208 | 16 | 30.54 |
| pt_llm_dec_b1_l2048 | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 2.75 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.63 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 71.82 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_c565408b0b960e84 | 64,1,1 | 128,1,1 | 231 | 36000 | 16 | 20.74 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 2.81 |
| pt_llm_dec_b1_l8192 | mapal_tile_f6179c75ddc8cf77 | 128,1,1 | 256,1,1 | 86 | 38208 | 16 | 118.63 |
| pt_llm_dec_b1_l8192 | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.93 |
| pt_llm_dec_b1_l8192 | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 74.73 |
| pt_llm_dec_b1_l8192 | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 3.10 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.74 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 74.99 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_de0a699c5243ecf8 | 64,1,1 | 128,1,1 | 231 | 36000 | 16 | 74.97 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 3.04 |

Bundle ab5 (shipped = `off-lane-stream`; before = `off-lane-stream+split-skip`):

| program / arm | kernel | grid | block | regs | smem | launches | mean µs |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| pt_llm_dec_b1_l2048 | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.81 |
| pt_llm_dec_b1_l2048 | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 71.47 |
| pt_llm_dec_b1_l2048 | mapal_tile_f18ae55c490d8fac | 32,1,1 | 256,1,1 | 110 | 40608 | 16 | 21.85 |
| pt_llm_dec_b1_l2048 | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 2.99 |
| pt_llm_dec_b1_l2048 | mapal_tile_05660784d4095f1f | 16,1,1 | 256,1,1 | 39 | 0 | 16 | 1.59 |
| pt_llm_dec_b1_l2048 | mapal_tile_e776ae501b0c761c | 16,1,1 | 256,1,1 | 18 | 0 | 16 | 1.51 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.69 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 71.63 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_c565408b0b960e84 | 64,1,1 | 128,1,1 | 231 | 36000 | 16 | 20.77 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 3.01 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_05660784d4095f1f | 16,1,1 | 256,1,1 | 39 | 0 | 16 | 1.59 |
| pt_llm_dec_b1_l2048.off-lane-stream | mapal_tile_e776ae501b0c761c | 16,1,1 | 256,1,1 | 18 | 0 | 16 | 1.52 |
| pt_llm_dec_b1_l2048.off-lane-stream+split-skip | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 114.18 |
| pt_llm_dec_b1_l2048.off-lane-stream+split-skip | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 73.32 |
| pt_llm_dec_b1_l2048.off-lane-stream+split-skip | mapal_tile_9cd30fe356bde618 | 16,32,1 | 32,1,1 | 198 | 16896 | 16 | 10.07 |
| pt_llm_dec_b1_l2048.off-lane-stream+split-skip | mapal_tile_288692d41a9c3600 | 1,512,1 | 32,1,1 | 142 | 16896 | 16 | 10.04 |
| pt_llm_dec_b1_l2048.off-lane-stream+split-skip | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 2.78 |
| pt_llm_dec_b1_l2048.off-lane-stream+split-skip | mapal_tile_1a90b2286ef5f35a | 32,1,1 | 256,1,1 | 28 | 10240 | 16 | 2.06 |
| pt_llm_dec_b1_l8192 | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.52 |
| pt_llm_dec_b1_l8192 | mapal_tile_7b2a50521d0065c8 | 32,1,1 | 256,1,1 | 110 | 40608 | 16 | 79.09 |
| pt_llm_dec_b1_l8192 | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 74.86 |
| pt_llm_dec_b1_l8192 | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 3.11 |
| pt_llm_dec_b1_l8192 | mapal_tile_05660784d4095f1f | 16,1,1 | 256,1,1 | 39 | 0 | 16 | 1.70 |
| pt_llm_dec_b1_l8192 | mapal_tile_e776ae501b0c761c | 16,1,1 | 256,1,1 | 18 | 0 | 16 | 1.58 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 112.91 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_de0a699c5243ecf8 | 64,1,1 | 128,1,1 | 231 | 36000 | 16 | 75.22 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 74.93 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_44ec604e5803952e | 1,1,1 | 256,1,1 | 38 | 0 | 16 | 3.08 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_05660784d4095f1f | 16,1,1 | 256,1,1 | 39 | 0 | 16 | 1.70 |
| pt_llm_dec_b1_l8192.off-lane-stream | mapal_tile_e776ae501b0c761c | 16,1,1 | 256,1,1 | 18 | 0 | 16 | 1.54 |
| pt_llm_dec_b1_l8192.off-lane-stream+split-skip | mapal_tile_4eb3d8c458e6239f | 6,16,1 | 256,1,1 | 40 | 0 | 16 | 115.59 |
| pt_llm_dec_b1_l8192.off-lane-stream+split-skip | mapal_tile_7e35bc37052ca0a1 | 4,32,1 | 256,1,1 | 39 | 0 | 16 | 77.81 |
| pt_llm_dec_b1_l8192.off-lane-stream+split-skip | mapal_tile_6a96b050892efa0e | 1,1024,1 | 32,1,1 | 199 | 16896 | 16 | 38.21 |
| pt_llm_dec_b1_l8192.off-lane-stream+split-skip | mapal_tile_6e24776c8a075030 | 64,16,1 | 32,1,1 | 255 | 16896 | 16 | 37.80 |
| pt_llm_dec_b1_l8192.off-lane-stream+split-skip | mapal_tile_b197244323930693 | 128,1,1 | 256,1,1 | 37 | 2048 | 32 | 2.47 |
| pt_llm_dec_b1_l8192.off-lane-stream+split-skip | mapal_tile_6c41691a20154d2f | 16,1,1 | 256,1,1 | 39 | 0 | 16 | 2.66 |
