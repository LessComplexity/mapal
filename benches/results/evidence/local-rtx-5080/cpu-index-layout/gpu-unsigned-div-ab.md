| program | face | ON (rules) ms | OFF ms | OFF ÷ ON | null ÷ ON |
| --- | --- | ---: | ---: | --- | --- |
| pt_attn_1024_64 | _default | 0.0361 | 0.0368 | 1.02× [0.95, 1.04] p=0.363 no clear difference | 1.00× [0.98, 1.02] p=0.929 no clear difference |
| pt_causal_1024_256 | _default | 12.7360 | 12.8393 | 1.01× [0.99, 1.02] p=0.779 no clear difference | 1.00× [0.99, 1.02] p=0.460 no clear difference |
| pt_convmc_8_64_56_3 | _default | 0.0825 | 0.0837 | 1.01× [0.98, 1.03] p=0.031 no clear difference | 1.01× [0.99, 1.02] p=0.145 no clear difference |
| pt_convmc_8_64_56_3_tf32 | _default | 0.0822 | 0.0846 | 1.03× [1.01, 1.05] p<0.001 faster | 0.99× [0.98, 1.03] p=0.469 no clear difference |
| pt_decode_1024_256 | _default | 7.3714 | 7.4135 | 1.01× [0.98, 1.04] p=0.745 no clear difference | 1.00× [0.96, 1.03] p=0.525 no clear difference |
| pt_diamond_2048 | _default | 1.3815 | 1.3817 | 1.00× [1.00, 1.00] p=0.918 no clear difference | 1.00× [1.00, 1.00] p=0.679 no clear difference |
| pt_epi_4096 | _default | 3.7202 | 3.7279 | 1.00× [1.00, 1.00] p=0.092 no clear difference | 1.00× [1.00, 1.00] p=0.012 faster |
| pt_fanout_2048 | _default | 0.9196 | 0.9206 | 1.00× [1.00, 1.00] p=0.101 no clear difference | 1.00× [1.00, 1.00] p=0.906 no clear difference |
| pt_gen_1024_512_256 | _default | 6.1983 | 6.3348 | 1.02× [0.98, 1.05] p=0.515 no clear difference | 0.98× [0.94, 1.01] p=0.152 no clear difference |
| pt_indep_2048 | _default | 0.9565 | 0.9568 | 1.00× [1.00, 1.00] p=0.469 no clear difference | 1.00× [1.00, 1.00] p=0.574 no clear difference |
| pt_indep_512 | _default | 0.0471 | 0.0485 | 1.03× [1.01, 1.11] p<0.001 faster | 0.90× [0.87, 0.97] p<0.001 slower |
| pt_loop_4096 | _default | 26.9569 | 27.0180 | 1.00× [1.00, 1.02] p=0.049 no clear difference | 1.00× [1.00, 1.00] p=0.249 no clear difference |
| pt_loopmm_1024_8 | _default | 0.6120 | 0.6136 | 1.00× [1.00, 1.01] p=0.051 no clear difference | 1.00× [1.00, 1.01] p=0.128 no clear difference |
| pt_mlp2_2048 | _default | 1.8264 | 1.8278 | 1.00× [1.00, 1.00] p=0.098 no clear difference | 1.00× [1.00, 1.00] p=0.605 no clear difference |
| pt_mlp_2048 | _default | 0.8880 | 0.8903 | 1.00× [1.00, 1.00] p=0.017 faster | 1.00× [1.00, 1.00] p=0.976 no clear difference |
| pt_mlp_512 | _default | 0.0439 | 0.0466 | 1.06× [1.01, 1.09] p=0.001 faster | 1.03× [0.98, 1.06] p=0.383 no clear difference |
| pt_pj_m16_n18432_k7168 | _default | 0.6005 | 0.6014 | 1.00× [1.00, 1.00] p=0.268 no clear difference | 1.00× [1.00, 1.01] p=0.152 no clear difference |
| pt_pj_m16_n2048_k7168 | _default | 0.0425 | 0.0430 | 1.01× [0.97, 1.05] p=0.096 no clear difference | 0.91× [0.89, 0.92] p<0.001 slower |
| pt_pj_m1_n18432_k7168 | _default | 0.5859 | 0.5869 | 1.00× [0.99, 1.01] p=0.779 no clear difference | 1.00× [0.99, 1.01] p=0.408 no clear difference |
| pt_pj_m1_n2048_k7168 | _default | 0.0281 | 0.0290 | 1.03× [0.98, 1.11] p=0.027 no clear difference | 0.93× [0.89, 1.03] p=0.171 no clear difference |
| pt_prefill_1024_512_256 | _default | 6.6723 | 6.6677 | 1.00× [0.98, 1.00] p=0.114 no clear difference | 1.00× [0.98, 1.01] p=0.220 no clear difference |
| pt_rowsum_2048 | _default | 0.4581 | 0.4571 | 1.00× [0.99, 1.00] p=0.212 no clear difference | 1.00× [0.99, 1.00] p=0.723 no clear difference |
| pt_rowsum_4096 | _default | 3.9609 | 3.9377 | 0.99× [0.99, 1.00] p=0.089 no clear difference | 0.99× [0.99, 1.01] p=0.243 no clear difference |
| pt_rt_mlp2_1024 | _default | 2.7560 | 2.7524 | 1.00× [0.93, 1.07] p=0.953 no clear difference | 1.00× [0.93, 1.08] p=0.882 no clear difference |
| pt_rt_mlp2_2048 | _default | 15.6588 | 15.9435 | 1.02× [1.02, 1.02] p=0.317 no clear difference | 0.98× [0.98, 0.98] p=0.317 no clear difference |

32 programs; OFF slower (ON wins) 4, OFF faster (ON loses) 0
