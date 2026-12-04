
### alloff ÷ on

| row | on 1 | alloff 1 | alloff ÷ on at 1 | on 64 | alloff 64 | alloff ÷ on at 64 | on best | alloff best | alloff ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9603 | 0.9867 | 1.03× [1.02, 1.04] p=0.004 faster | 0.1154 | 0.2242 | 1.94× [1.48, 2.13] p<0.001 faster | 0.1154 (64) | 0.2242 (64) | 1.94× [1.48, 2.13] p<0.001 faster |
| conv2d | 0.1090 | 0.1089 | 1.00× [0.97, 1.04] p=0.983 no clear difference | 0.1447 | 0.1219 | 0.84× [0.70, 1.16] p=0.633 no clear difference | 0.1090 (1) | 0.1089 (1) | 1.00× [0.97, 1.04] p=0.983 no clear difference |
| saxpy | 0.1130 | 0.1167 | 1.03× [0.96, 1.15] p=0.191 no clear difference | 0.1835 | 0.1213 | 0.66× [0.48, 0.82] p=0.006 slower | 0.1130 (1) | 0.1167 (1) | 1.03× [0.96, 1.15] p=0.191 no clear difference |
| reduce | 0.0327 | 0.0332 | 1.01× [1.01, 1.03] p=0.004 faster | 0.0540 | 0.0766 | 1.42× [1.19, 2.34] p<0.001 faster | 0.0327 (1) | 0.0332 (1) | 1.01× [1.01, 1.03] p=0.004 faster |
| transpose | 0.7308 | 1.1564 | 1.58× [1.52, 1.59] p<0.001 faster | 0.1718 | 0.2815 | 1.64× [1.19, 2.01] p<0.001 faster | 0.1718 (64) | 0.2815 (64) | 1.64× [1.19, 2.01] p<0.001 faster |
| gather | 0.5758 | 0.6919 | 1.20× [1.12, 1.31] p<0.001 faster | 0.2599 | 0.2753 | 1.06× [0.98, 1.15] p=0.130 no clear difference | 0.2599 (64) | 0.2753 (64) | 1.06× [0.98, 1.15] p=0.130 no clear difference |

### nounsigned ÷ on

| row | on 1 | nounsigned 1 | nounsigned ÷ on at 1 | on 64 | nounsigned 64 | nounsigned ÷ on at 64 | on best | nounsigned best | nounsigned ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9603 | 0.9607 | 1.00× [1.00, 1.01] p=0.576 no clear difference | 0.1154 | 0.1238 | 1.07× [0.86, 1.42] p=0.724 no clear difference | 0.1154 (64) | 0.1238 (64) | 1.07× [0.86, 1.42] p=0.724 no clear difference |
| conv2d | 0.1090 | 0.1075 | 0.99× [0.95, 1.02] p=0.141 no clear difference | 0.1447 | 0.1125 | 0.78× [0.47, 1.21] p=0.221 no clear difference | 0.1090 (1) | 0.1075 (1) | 0.99× [0.95, 1.02] p=0.141 no clear difference |
| saxpy | 0.1130 | 0.1104 | 0.98× [0.93, 1.04] p=0.395 no clear difference | 0.1835 | 0.1275 | 0.69× [0.20, 1.01] p=0.017 no clear difference | 0.1130 (1) | 0.1104 (1) | 0.98× [0.93, 1.04] p=0.395 no clear difference |
| reduce | 0.0327 | 0.0327 | 1.00× [0.99, 1.01] p=0.678 no clear difference | 0.0540 | 0.0472 | 0.87× [0.76, 1.40] p=0.548 no clear difference | 0.0327 (1) | 0.0327 (1) | 1.00× [0.99, 1.01] p=0.678 no clear difference |
| transpose | 0.7308 | 0.8425 | 1.15× [1.11, 1.20] p<0.001 faster | 0.1718 | 0.1955 | 1.14× [0.82, 1.24] p=0.604 no clear difference | 0.1718 (64) | 0.1955 (64) | 1.14× [0.82, 1.24] p=0.604 no clear difference |
| gather | 0.5758 | 0.6896 | 1.20× [1.10, 1.30] p=0.002 faster | 0.2599 | 0.2644 | 1.02× [0.96, 1.05] p=0.836 no clear difference | 0.2599 (64) | 0.2644 (64) | 1.02× [0.96, 1.05] p=0.836 no clear difference |

### nonest ÷ on

| row | on 1 | nonest 1 | nonest ÷ on at 1 | on 64 | nonest 64 | nonest ÷ on at 64 | on best | nonest best | nonest ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9603 | 0.9601 | 1.00× [1.00, 1.00] p=0.885 no clear difference | 0.1154 | 0.1179 | 1.02× [0.81, 1.15] p=0.820 no clear difference | 0.1154 (64) | 0.1179 (64) | 1.02× [0.81, 1.15] p=0.820 no clear difference |
| conv2d | 0.1090 | 0.1081 | 0.99× [0.95, 1.03] p=0.351 no clear difference | 0.1447 | 0.0771 | 0.53× [0.39, 0.91] p=0.012 slower | 0.1090 (1) | 0.0771 (64) | 0.71× [0.57, 1.19] p=0.040 no clear difference |
| saxpy | 0.1130 | 0.1112 | 0.98× [0.92, 1.04] p=0.310 no clear difference | 0.1835 | 0.1323 | 0.72× [0.17, 0.92] p=0.010 slower | 0.1130 (1) | 0.1112 (1) | 0.98× [0.92, 1.04] p=0.310 no clear difference |
| reduce | 0.0327 | 0.0326 | 1.00× [0.99, 1.01] p=0.756 no clear difference | 0.0540 | 0.0466 | 0.86× [0.65, 1.41] p=0.548 no clear difference | 0.0327 (1) | 0.0326 (1) | 1.00× [0.99, 1.01] p=0.756 no clear difference |
| transpose | 0.7308 | 0.9395 | 1.29× [1.24, 1.33] p<0.001 faster | 0.1718 | 0.2147 | 1.25× [0.93, 1.38] p=0.120 no clear difference | 0.1718 (64) | 0.2147 (64) | 1.25× [0.93, 1.38] p=0.120 no clear difference |
| gather | 0.5758 | 0.5680 | 0.99× [0.92, 1.07] p=0.395 no clear difference | 0.2599 | 0.2560 | 0.98× [0.92, 1.03] p=0.254 no clear difference | 0.2599 (64) | 0.2560 (64) | 0.98× [0.92, 1.03] p=0.254 no clear difference |

### nossa ÷ on

| row | on 1 | nossa 1 | nossa ÷ on at 1 | on 64 | nossa 64 | nossa ÷ on at 64 | on best | nossa best | nossa ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9603 | 0.9851 | 1.03× [1.02, 1.04] p=0.004 faster | 0.1154 | 0.1259 | 1.09× [0.86, 1.27] p=0.237 no clear difference | 0.1154 (64) | 0.1259 (64) | 1.09× [0.86, 1.27] p=0.237 no clear difference |
| conv2d | 0.1090 | 0.1076 | 0.99× [0.94, 1.02] p=0.361 no clear difference | 0.1447 | 0.0778 | 0.54× [0.44, 0.98] p=0.014 slower | 0.1090 (1) | 0.0778 (64) | 0.71× [0.62, 1.13] p=0.120 no clear difference |
| saxpy | 0.1130 | 0.1099 | 0.97× [0.92, 1.04] p=0.310 no clear difference | 0.1835 | 0.1665 | 0.91× [0.18, 1.13] p=0.059 no clear difference | 0.1130 (1) | 0.1099 (1) | 0.97× [0.92, 1.04] p=0.310 no clear difference |
| reduce | 0.0327 | 0.0326 | 1.00× [0.99, 1.01] p=0.604 no clear difference | 0.0540 | 0.0440 | 0.82× [0.63, 1.53] p=0.520 no clear difference | 0.0327 (1) | 0.0326 (1) | 1.00× [0.99, 1.01] p=0.604 no clear difference |
| transpose | 0.7308 | 0.7291 | 1.00× [0.97, 1.05] p=0.983 no clear difference | 0.1718 | 0.1820 | 1.06× [0.75, 1.23] p=0.787 no clear difference | 0.1718 (64) | 0.1820 (64) | 1.06× [0.75, 1.23] p=0.787 no clear difference |
| gather | 0.5758 | 0.5660 | 0.98× [0.93, 1.07] p=0.633 no clear difference | 0.2599 | 0.2530 | 0.97× [0.92, 1.03] p=0.221 no clear difference | 0.2599 (64) | 0.2530 (64) | 0.97× [0.92, 1.03] p=0.221 no clear difference |

### noalign ÷ on

| row | on 1 | noalign 1 | noalign ÷ on at 1 | on 64 | noalign 64 | noalign ÷ on at 64 | on best | noalign best | noalign ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9603 | 0.9699 | 1.01× [1.01, 1.03] p=0.004 faster | 0.1154 | 0.1406 | 1.22× [0.96, 1.47] p=0.059 no clear difference | 0.1154 (64) | 0.1406 (64) | 1.22× [0.96, 1.47] p=0.059 no clear difference |
| conv2d | 0.1090 | 0.1087 | 1.00× [0.96, 1.05] p=0.983 no clear difference | 0.1447 | 0.0725 | 0.50× [0.40, 0.99] p=0.008 slower | 0.1090 (1) | 0.0725 (64) | 0.67× [0.54, 1.14] p=0.254 no clear difference |
| saxpy | 0.1130 | 0.1180 | 1.04× [0.97, 1.15] p=0.085 no clear difference | 0.1835 | 0.0864 | 0.47× [0.15, 0.95] p=0.017 slower | 0.1130 (1) | 0.0864 (64) | 0.76× [0.31, 1.38] p=0.290 no clear difference |
| reduce | 0.0327 | 0.0333 | 1.02× [1.01, 1.04] p=0.002 faster | 0.0540 | 0.0439 | 0.81× [0.63, 1.31] p=0.213 no clear difference | 0.0327 (1) | 0.0333 (1) | 1.02× [1.01, 1.04] p=0.002 faster |
| transpose | 0.7308 | 0.7970 | 1.09× [1.05, 1.11] p<0.001 faster | 0.1718 | 0.1845 | 1.07× [0.75, 1.21] p=0.756 no clear difference | 0.1718 (64) | 0.1845 (64) | 1.07× [0.75, 1.21] p=0.756 no clear difference |
| gather | 0.5758 | 0.5694 | 0.99× [0.94, 1.09] p=0.756 no clear difference | 0.2599 | 0.2629 | 1.01× [0.95, 1.05] p=0.756 no clear difference | 0.2599 (64) | 0.2629 (64) | 1.01× [0.95, 1.05] p=0.756 no clear difference |

### nofence ÷ on

| row | on 1 | nofence 1 | nofence ÷ on at 1 | on 64 | nofence 64 | nofence ÷ on at 64 | on best | nofence best | nofence ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9603 | 0.9606 | 1.00× [1.00, 1.01] p=0.852 no clear difference | 0.1154 | 0.1823 | 1.58× [1.19, 1.83] p<0.001 faster | 0.1154 (64) | 0.1823 (64) | 1.58× [1.19, 1.83] p<0.001 faster |
| conv2d | 0.1090 | 0.1074 | 0.98× [0.94, 1.02] p=0.141 no clear difference | 0.1447 | 0.1247 | 0.86× [0.68, 1.19] p=0.206 no clear difference | 0.1090 (1) | 0.1074 (1) | 0.98× [0.94, 1.02] p=0.141 no clear difference |
| saxpy | 0.1130 | 0.1144 | 1.01× [0.94, 1.05] p=0.694 no clear difference | 0.1835 | 0.2514 | 1.37× [0.70, 1.86] p=0.221 no clear difference | 0.1130 (1) | 0.1144 (1) | 1.01× [0.94, 1.05] p=0.694 no clear difference |
| reduce | 0.0327 | 0.0324 | 0.99× [0.98, 1.00] p=0.191 no clear difference | 0.0540 | 0.0752 | 1.39× [0.85, 2.12] p=0.010 no clear difference | 0.0327 (1) | 0.0324 (1) | 0.99× [0.98, 1.00] p=0.191 no clear difference |
| transpose | 0.7308 | 0.7380 | 1.01× [0.97, 1.06] p=0.663 no clear difference | 0.1718 | 0.2005 | 1.17× [0.85, 1.25] p=0.633 no clear difference | 0.1718 (64) | 0.2005 (64) | 1.17× [0.85, 1.25] p=0.633 no clear difference |
| gather | 0.5758 | 0.5650 | 0.98× [0.91, 1.08] p=0.576 no clear difference | 0.2599 | 0.2626 | 1.01× [0.93, 1.04] p=0.576 no clear difference | 0.2599 (64) | 0.2626 (64) | 1.01× [0.93, 1.04] p=0.576 no clear difference |

### nopin ÷ on

| row | on 1 | nopin 1 | nopin ÷ on at 1 | on 64 | nopin 64 | nopin ÷ on at 64 | on best | nopin best | nopin ÷ on (best of each) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| fir | 0.9603 | 0.9626 | 1.00× [1.00, 1.03] p=0.254 no clear difference | 0.1154 | 0.2241 | 1.94× [1.31, 2.35] p<0.001 faster | 0.1154 (64) | 0.2241 (64) | 1.94× [1.31, 2.35] p<0.001 faster |
| conv2d | 0.1090 | 0.1096 | 1.01× [0.95, 1.07] p=0.694 no clear difference | 0.1447 | 0.1058 | 0.73× [0.60, 1.12] p=0.078 no clear difference | 0.1090 (1) | 0.1058 (64) | 0.97× [0.87, 1.17] p=0.756 no clear difference |
| saxpy | 0.1130 | 0.1168 | 1.03× [0.95, 1.24] p=0.419 no clear difference | 0.1835 | 0.1149 | 0.63× [0.45, 0.76] p=0.005 slower | 0.1130 (1) | 0.1149 (64) | 1.02× [0.95, 1.08] p=0.787 no clear difference |
| reduce | 0.0327 | 0.0324 | 0.99× [0.98, 1.01] p=0.494 no clear difference | 0.0540 | 0.0669 | 1.24× [1.06, 1.89] p<0.001 faster | 0.0327 (1) | 0.0324 (1) | 0.99× [0.98, 1.01] p=0.494 no clear difference |
| transpose | 0.7308 | 0.7656 | 1.05× [0.99, 1.05] p=0.330 no clear difference | 0.1718 | 0.2712 | 1.58× [1.19, 1.89] p<0.001 faster | 0.1718 (64) | 0.2712 (64) | 1.58× [1.19, 1.89] p<0.001 faster |
| gather | 0.5758 | 0.5765 | 1.00× [0.91, 1.10] p=0.756 no clear difference | 0.2599 | 0.2733 | 1.05× [0.92, 1.12] p=0.576 no clear difference | 0.2599 (64) | 0.2733 (64) | 1.05× [0.92, 1.12] p=0.576 no clear difference |
