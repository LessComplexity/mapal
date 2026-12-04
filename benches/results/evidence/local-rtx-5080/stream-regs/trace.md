# stream-regs CUPTI traces (bundle stream-regs/ab, ktrace.cpp, one process an arm, mean µs a launch; top 4 kernels)

| program / arm | kernel | grid | block | regs | smem | launches | mean µs |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| pt_llm_dec_b32_l2048_f8w | mapal_tile_b33269141d1bcda7 | 256,1,1 | 64,1,1 | 115 | 19104 | 16 | 646.26 |
| pt_llm_dec_b32_l2048_f8w | mapal_tile_9a32312b734fc32b | 96,8,1 | 32,1,1 | 149 | 1536 | 16 | 62.82 |
| pt_llm_dec_b32_l2048_f8w | mapal_tile_9019e0a882564214 | 64,16,1 | 32,1,1 | 128 | 1536 | 16 | 44.88 |
| pt_llm_dec_b32_l2048_f8w | mapal_tile_bcc13660531e5ec9 | 98320,1,1 | 256,1,1 | 39 | 0 | 1 | 299.39 |
| pt_llm_dec_b32_l2048_f8w.off-distinct-price | mapal_tile_b71fd53a8244b30a | 1,1024,1 | 32,1,1 | 199 | 16896 | 16 | 311.41 |
| pt_llm_dec_b32_l2048_f8w.off-distinct-price | mapal_tile_7001e38618812d98 | 16,256,1 | 32,1,1 | 253 | 16896 | 16 | 307.23 |
| pt_llm_dec_b32_l2048_f8w.off-distinct-price | mapal_tile_9a32312b734fc32b | 96,8,1 | 32,1,1 | 149 | 1536 | 16 | 63.13 |
| pt_llm_dec_b32_l2048_f8w.off-distinct-price | mapal_tile_9019e0a882564214 | 64,16,1 | 32,1,1 | 128 | 1536 | 16 | 44.50 |
| pt_llm_dec_b32_l2048 | mapal_tile_8d701498aed7504e | 256,1,1 | 64,1,1 | 115 | 19104 | 16 | 639.20 |
| pt_llm_dec_b32_l2048 | mapal_tile_490a3c41a6ecd611 | 96,4,1 | 32,1,1 | 143 | 1536 | 16 | 125.55 |
| pt_llm_dec_b32_l2048 | mapal_tile_d27c582cca1d6b6f | 64,16,1 | 32,1,1 | 128 | 1536 | 16 | 77.10 |
| pt_llm_dec_b32_l2048 | mapal_tile_6631b2e7cfb16cb6 | 4,1,1 | 256,1,1 | 38 | 0 | 16 | 3.49 |
| pt_llm_dec_b32_l2048.off-distinct-price | mapal_tile_3a01f0a8e547e8b6 | 1,1024,1 | 32,1,1 | 199 | 16896 | 16 | 311.62 |
| pt_llm_dec_b32_l2048.off-distinct-price | mapal_tile_0f4a9eccf4d0abd4 | 16,256,1 | 32,1,1 | 253 | 16896 | 16 | 307.16 |
| pt_llm_dec_b32_l2048.off-distinct-price | mapal_tile_490a3c41a6ecd611 | 96,4,1 | 32,1,1 | 143 | 1536 | 16 | 126.83 |
| pt_llm_dec_b32_l2048.off-distinct-price | mapal_tile_d27c582cca1d6b6f | 64,16,1 | 32,1,1 | 128 | 1536 | 16 | 79.99 |
