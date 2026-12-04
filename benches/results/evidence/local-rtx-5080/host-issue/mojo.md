# Mapal ÷ hand Mojo, same session

## round 3 (the A/B bundle; Mojo right after the ON / OFF run)
| stem | Mojo leg | n | Mojo ms | Mapal ON ms | Mapal OFF ms | ON / Mojo [95 %] | p | OFF / Mojo [95 %] |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| pt_causal_1024_256 | mojo | 30 | 8.0472 | 8.6745 | 12.0940 | 1.078 [1.065, 1.091] | 2.9e-11 | 1.503 [1.488, 1.522] |
| pt_gen_1024_512_256 | mojo | 30 | 4.3960 | 4.3924 | 6.1612 | 0.999 [0.987, 1.014] | 0.74 | 1.402 [1.386, 1.421] |
| pt_prefill_1024_512_256 | mojo | 30 | 4.3929 | 4.4616 | 6.1625 | 1.016 [1.008, 1.032] | 7.5e-06 | 1.403 [1.395, 1.414] |

## the safety-net session (the full suite's ON; Mojo right after it; decode included)
| stem | Mojo leg | n | Mojo ms | Mapal ON ms | Mapal OFF ms | ON / Mojo [95 %] | p | OFF / Mojo [95 %] |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| pt_causal_1024_256 | mojo | 30 | 8.1082 | 8.5742 | - | 1.057 [1.048, 1.063] | 2.9e-11 | - |
| pt_decode_1024_256 | mojo | 30 | 6.1749 | 6.8243 | - | 1.105 [1.096, 1.112] | 2.9e-11 | - |
| pt_gen_1024_512_256 | mojo | 30 | 4.3454 | 4.4344 | - | 1.020 [1.004, 1.036] | 0.012 | - |
| pt_prefill_1024_512_256 | mojo | 30 | 4.3443 | 4.6069 | - | 1.060 [1.028, 1.139] | 2.3e-07 | - |
