# exp68 panel A: 30 seeds, window 400

| cell | arm | coverage [95% CI] | worst-50 cov. | tones [95% CI] | denial |
|---|---|---|---|---|---|
| strong / lfsr | ideal (no blanking) | 0.999 [0.998, 1.000] | 0.994 | 1.022 [1.013, 1.032] | 0.999 |
| strong / lfsr | naive | 0.999 [0.999, 0.999] | 0.992 | 15.260 [15.033, 15.463] | 0.999 |
| strong / lfsr | look-through 1/5 | 1.000 [1.000, 1.000] | 1.000 | 1.271 [1.217, 1.335] | 0.800 |
| strong / lfsr | IPW (est. propensity) | 0.999 [0.999, 1.000] | 0.993 | 14.309 [14.071, 14.530] | 0.999 |
| strong / lfsr | DR (est. propensity) | 0.999 [0.999, 1.000] | 0.995 | 15.859 [15.846, 15.872] | 0.999 |
| strong / lfsr | IPW (sensor propensity) | 0.998 [0.998, 0.999] | 0.987 | 6.230 [5.717, 6.688] | 0.998 |
| strong / lfsr | CaM | 0.997 [0.996, 0.998] | 0.983 | 1.733 [1.581, 1.911] | 0.997 |
| strong / markov | ideal (no blanking) | 0.915 [0.912, 0.919] | 0.844 | 11.041 [10.756, 11.344] | 0.915 |
| strong / markov | naive | 0.997 [0.996, 0.997] | 0.977 | 15.937 [15.911, 15.957] | 0.997 |
| strong / markov | look-through 1/5 | 0.913 [0.906, 0.921] | 0.837 | 14.195 [13.967, 14.391] | 0.732 |
| strong / markov | IPW (est. propensity) | 0.988 [0.986, 0.989] | 0.957 | 15.788 [15.756, 15.819] | 0.988 |
| strong / markov | DR (est. propensity) | 0.994 [0.992, 0.995] | 0.977 | 15.898 [15.895, 15.902] | 0.994 |
| strong / markov | IPW (sensor propensity) | 0.915 [0.912, 0.917] | 0.857 | 14.385 [14.280, 14.487] | 0.915 |
| strong / markov | CaM | 0.903 [0.901, 0.905] | 0.839 | 14.206 [14.068, 14.334] | 0.903 |
| strong / csprng | ideal (no blanking) | 0.903 [0.900, 0.905] | 0.829 | 14.405 [14.318, 14.486] | 0.903 |
| strong / csprng | naive | 0.997 [0.996, 0.997] | 0.977 | 15.951 [15.931, 15.968] | 0.997 |
| strong / csprng | look-through 1/5 | 0.895 [0.888, 0.902] | 0.803 | 14.349 [14.238, 14.450] | 0.715 |
| strong / csprng | IPW (est. propensity) | 0.987 [0.986, 0.989] | 0.959 | 15.804 [15.759, 15.841] | 0.987 |
| strong / csprng | DR (est. propensity) | 0.993 [0.992, 0.995] | 0.975 | 15.896 [15.890, 15.901] | 0.993 |
| strong / csprng | IPW (sensor propensity) | 0.910 [0.908, 0.913] | 0.851 | 14.577 [14.494, 14.649] | 0.910 |
| strong / csprng | CaM | 0.900 [0.898, 0.902] | 0.835 | 14.492 [14.417, 14.567] | 0.900 |
| strong / reactive lfsr | ideal (no blanking) | 0.900 [0.897, 0.903] | 0.831 | 14.570 [14.486, 14.645] | 0.900 |
| strong / reactive lfsr | naive | 0.996 [0.996, 0.997] | 0.972 | 15.930 [15.912, 15.948] | 0.996 |
| strong / reactive lfsr | look-through 1/5 | 0.903 [0.895, 0.911] | 0.814 | 14.786 [14.652, 14.909] | 0.724 |
| strong / reactive lfsr | IPW (est. propensity) | 0.989 [0.987, 0.990] | 0.961 | 15.817 [15.775, 15.851] | 0.989 |
| strong / reactive lfsr | DR (est. propensity) | 0.993 [0.992, 0.995] | 0.971 | 15.899 [15.894, 15.903] | 0.993 |
| strong / reactive lfsr | IPW (sensor propensity) | 0.912 [0.910, 0.915] | 0.851 | 14.859 [14.788, 14.930] | 0.912 |
| strong / reactive lfsr | CaM | 0.898 [0.896, 0.901] | 0.839 | 14.640 [14.559, 14.722] | 0.898 |
| typical / lfsr | ideal (no blanking) | 1.000 [1.000, 1.000] | 0.999 | 1.279 [1.194, 1.377] | 1.000 |
| typical / lfsr | naive | 1.000 [0.999, 1.000] | 0.997 | 15.767 [15.686, 15.843] | 1.000 |
| typical / lfsr | look-through 1/5 | 1.000 [1.000, 1.000] | 0.999 | 2.133 [1.888, 2.376] | 0.800 |
| typical / lfsr | IPW (est. propensity) | 0.998 [0.997, 0.999] | 0.989 | 15.136 [14.951, 15.322] | 0.998 |
| typical / lfsr | DR (est. propensity) | 0.999 [0.998, 0.999] | 0.993 | 15.878 [15.866, 15.888] | 0.999 |
| typical / lfsr | IPW (sensor propensity) | 0.997 [0.996, 0.998] | 0.979 | 11.947 [11.661, 12.212] | 0.997 |
| typical / lfsr | CaM | 0.993 [0.991, 0.994] | 0.965 | 2.558 [2.092, 3.128] | 0.993 |
| typical / markov | ideal (no blanking) | 0.919 [0.913, 0.924] | 0.844 | 12.915 [12.722, 13.121] | 0.919 |
| typical / markov | naive | 0.996 [0.995, 0.997] | 0.973 | 15.941 [15.925, 15.957] | 0.996 |
| typical / markov | look-through 1/5 | 0.903 [0.895, 0.912] | 0.809 | 14.077 [13.925, 14.231] | 0.720 |
| typical / markov | IPW (est. propensity) | 0.989 [0.987, 0.992] | 0.957 | 15.813 [15.779, 15.844] | 0.989 |
| typical / markov | DR (est. propensity) | 0.994 [0.992, 0.995] | 0.973 | 15.898 [15.894, 15.901] | 0.994 |
| typical / markov | IPW (sensor propensity) | 0.927 [0.924, 0.930] | 0.859 | 14.656 [14.563, 14.741] | 0.927 |
| typical / markov | CaM | 0.899 [0.895, 0.904] | 0.803 | 14.165 [14.011, 14.306] | 0.899 |
| typical / csprng | ideal (no blanking) | 0.904 [0.901, 0.907] | 0.823 | 14.436 [14.337, 14.541] | 0.904 |
| typical / csprng | naive | 0.996 [0.995, 0.997] | 0.973 | 15.942 [15.925, 15.958] | 0.996 |
| typical / csprng | look-through 1/5 | 0.900 [0.891, 0.908] | 0.811 | 14.337 [14.186, 14.497] | 0.719 |
| typical / csprng | IPW (est. propensity) | 0.990 [0.989, 0.992] | 0.963 | 15.836 [15.807, 15.860] | 0.990 |
| typical / csprng | DR (est. propensity) | 0.994 [0.993, 0.995] | 0.979 | 15.893 [15.889, 15.897] | 0.994 |
| typical / csprng | IPW (sensor propensity) | 0.924 [0.921, 0.928] | 0.860 | 14.814 [14.727, 14.893] | 0.924 |
| typical / csprng | CaM | 0.898 [0.894, 0.903] | 0.813 | 14.358 [14.265, 14.455] | 0.898 |
| typical / reactive lfsr | ideal (no blanking) | 0.896 [0.892, 0.901] | 0.807 | 14.591 [14.499, 14.681] | 0.896 |
| typical / reactive lfsr | naive | 0.995 [0.994, 0.996] | 0.967 | 15.925 [15.904, 15.944] | 0.995 |
| typical / reactive lfsr | look-through 1/5 | 0.896 [0.886, 0.906] | 0.799 | 14.595 [14.436, 14.742] | 0.716 |
| typical / reactive lfsr | IPW (est. propensity) | 0.988 [0.987, 0.990] | 0.954 | 15.818 [15.779, 15.852] | 0.988 |
| typical / reactive lfsr | DR (est. propensity) | 0.993 [0.991, 0.994] | 0.975 | 15.897 [15.893, 15.900] | 0.993 |
| typical / reactive lfsr | IPW (sensor propensity) | 0.921 [0.918, 0.924] | 0.848 | 14.886 [14.831, 14.939] | 0.921 |
| typical / reactive lfsr | CaM | 0.900 [0.896, 0.904] | 0.824 | 14.603 [14.523, 14.687] | 0.900 |
| contested / lfsr | ideal (no blanking) | 1.000 [1.000, 1.000] | 1.000 | 11.275 [10.920, 11.648] | 1.000 |
| contested / lfsr | naive | 0.999 [0.999, 1.000] | 0.993 | 15.936 [15.901, 15.967] | 0.999 |
| contested / lfsr | look-through 1/5 | 0.999 [0.999, 1.000] | 0.995 | 7.919 [7.157, 8.638] | 0.799 |
| contested / lfsr | IPW (est. propensity) | 0.996 [0.994, 0.998] | 0.977 | 15.841 [15.808, 15.871] | 0.996 |
| contested / lfsr | DR (est. propensity) | 0.997 [0.996, 0.998] | 0.982 | 15.899 [15.895, 15.902] | 0.997 |
| contested / lfsr | IPW (sensor propensity) | 0.992 [0.988, 0.995] | 0.961 | 14.912 [14.819, 15.005] | 0.992 |
| contested / lfsr | CaM | 0.976 [0.971, 0.981] | 0.887 | 7.356 [6.138, 8.507] | 0.976 |
| contested / markov | ideal (no blanking) | 0.912 [0.904, 0.919] | 0.816 | 14.124 [14.012, 14.236] | 0.912 |
| contested / markov | naive | 0.998 [0.997, 0.999] | 0.986 | 15.964 [15.944, 15.981] | 0.998 |
| contested / markov | look-through 1/5 | 0.901 [0.889, 0.912] | 0.793 | 14.240 [14.072, 14.400] | 0.720 |
| contested / markov | IPW (est. propensity) | 0.991 [0.989, 0.993] | 0.962 | 15.869 [15.847, 15.890] | 0.991 |
| contested / markov | DR (est. propensity) | 0.993 [0.992, 0.994] | 0.974 | 15.898 [15.893, 15.903] | 0.993 |
| contested / markov | IPW (sensor propensity) | 0.958 [0.954, 0.962] | 0.899 | 15.270 [15.221, 15.317] | 0.958 |
| contested / markov | CaM | 0.896 [0.886, 0.906] | 0.729 | 14.231 [14.026, 14.413] | 0.896 |
| contested / csprng | ideal (no blanking) | 0.902 [0.896, 0.909] | 0.804 | 14.499 [14.400, 14.591] | 0.902 |
| contested / csprng | naive | 0.999 [0.998, 1.000] | 0.992 | 15.985 [15.971, 15.997] | 0.999 |
| contested / csprng | look-through 1/5 | 0.891 [0.879, 0.902] | 0.781 | 14.238 [14.080, 14.376] | 0.711 |
| contested / csprng | IPW (est. propensity) | 0.990 [0.989, 0.992] | 0.961 | 15.844 [15.817, 15.868] | 0.990 |
| contested / csprng | DR (est. propensity) | 0.993 [0.992, 0.994] | 0.974 | 15.901 [15.897, 15.904] | 0.993 |
| contested / csprng | IPW (sensor propensity) | 0.955 [0.950, 0.959] | 0.898 | 15.295 [15.242, 15.345] | 0.955 |
| contested / csprng | CaM | 0.897 [0.886, 0.907] | 0.751 | 14.427 [14.227, 14.596] | 0.897 |
| contested / reactive lfsr | ideal (no blanking) | 0.891 [0.884, 0.898] | 0.797 | 14.657 [14.566, 14.752] | 0.891 |
| contested / reactive lfsr | naive | 0.998 [0.997, 0.999] | 0.985 | 15.971 [15.956, 15.984] | 0.998 |
| contested / reactive lfsr | look-through 1/5 | 0.882 [0.870, 0.894] | 0.772 | 14.512 [14.345, 14.677] | 0.707 |
| contested / reactive lfsr | IPW (est. propensity) | 0.991 [0.989, 0.993] | 0.961 | 15.848 [15.821, 15.874] | 0.991 |
| contested / reactive lfsr | DR (est. propensity) | 0.994 [0.993, 0.995] | 0.971 | 15.900 [15.895, 15.904] | 0.994 |
| contested / reactive lfsr | IPW (sensor propensity) | 0.950 [0.945, 0.955] | 0.889 | 15.269 [15.212, 15.325] | 0.950 |
| contested / reactive lfsr | CaM | 0.905 [0.896, 0.913] | 0.781 | 14.614 [14.483, 14.744] | 0.905 |

## Confidence sequences (CaM arm): final bound on the running miss rate

| cell | true miss | worst-case (Thm 11 ii) | realised (Thm 11 ii') | viol. ii | viol. ii' |
|---|---|---|---|---|---|
| strong / lfsr | 0.005 | 0.094 | 0.085 | 0.00 | 0.00 |
| strong / markov | 0.098 | 0.150 | 0.134 | 0.00 | 0.00 |
| strong / csprng | 0.100 | 0.149 | 0.133 | 0.00 | 0.00 |
| strong / reactive lfsr | 0.102 | 0.149 | 0.133 | 0.00 | 0.00 |
| typical / lfsr | 0.009 | 0.170 | 0.145 | 0.00 | 0.00 |
| typical / markov | 0.102 | 0.200 | 0.163 | 0.00 | 0.00 |
| typical / csprng | 0.102 | 0.198 | 0.161 | 0.00 | 0.00 |
| typical / reactive lfsr | 0.100 | 0.196 | 0.159 | 0.00 | 0.00 |
| contested / lfsr | 0.025 | 0.308 | 0.278 | 0.00 | 0.00 |
| contested / markov | 0.105 | 0.266 | 0.228 | 0.00 | 0.00 |
| contested / csprng | 0.102 | 0.262 | 0.223 | 0.00 | 0.00 |
| contested / reactive lfsr | 0.095 | 0.256 | 0.217 | 0.00 | 0.00 |

## Paired tests against CaM (Holm within metric)

| cell | arm vs CaM | metric | diff (arm - CaM) [95% CI] | p (Holm) |
|---|---|---|---|---|
| strong / lfsr | ideal (no blanking) | tones | -0.711 [-0.881, -0.556] | 0.0072 |
| strong / lfsr | ideal (no blanking) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| strong / lfsr | naive | tones | +13.527 [+13.335, +13.712] | 0.0072 |
| strong / lfsr | naive | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| strong / lfsr | look-through 1/5 | tones | -0.462 [-0.622, -0.318] | 0.0072 |
| strong / lfsr | look-through 1/5 | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| strong / lfsr | IPW (est. propensity) | tones | +12.575 [+12.324, +12.814] | 0.0072 |
| strong / lfsr | IPW (est. propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| strong / lfsr | DR (est. propensity) | tones | +14.126 [+13.954, +14.283] | 0.0072 |
| strong / lfsr | DR (est. propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| strong / lfsr | IPW (sensor propensity) | tones | +4.497 [+4.018, +4.970] | 0.0072 |
| strong / lfsr | IPW (sensor propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| strong / markov | ideal (no blanking) | tones | -3.166 [-3.447, -2.879] | 0.0072 |
| strong / markov | ideal (no blanking) | shortfall | -0.001 [-0.003, +0.000] | 1.0000 |
| strong / markov | naive | tones | +1.731 [+1.607, +1.864] | 0.0072 |
| strong / markov | naive | shortfall | -0.001 [-0.003, -0.000] | 0.4826 |
| strong / markov | look-through 1/5 | tones | -0.011 [-0.235, +0.207] | 1.0000 |
| strong / markov | look-through 1/5 | shortfall | +0.002 [-0.000, +0.004] | 1.0000 |
| strong / markov | IPW (est. propensity) | tones | +1.582 [+1.456, +1.715] | 0.0072 |
| strong / markov | IPW (est. propensity) | shortfall | -0.001 [-0.003, -0.000] | 0.4826 |
| strong / markov | DR (est. propensity) | tones | +1.692 [+1.566, +1.828] | 0.0072 |
| strong / markov | DR (est. propensity) | shortfall | -0.001 [-0.003, -0.000] | 0.4826 |
| strong / markov | IPW (sensor propensity) | tones | +0.178 [+0.037, +0.315] | 0.2540 |
| strong / markov | IPW (sensor propensity) | shortfall | -0.001 [-0.003, -0.000] | 0.4826 |
| strong / csprng | ideal (no blanking) | tones | -0.088 [-0.192, +0.015] | 1.0000 |
| strong / csprng | ideal (no blanking) | shortfall | -0.001 [-0.002, +0.000] | 1.0000 |
| strong / csprng | naive | tones | +1.459 [+1.383, +1.534] | 0.0072 |
| strong / csprng | naive | shortfall | -0.003 [-0.004, -0.001] | 0.0128 |
| strong / csprng | look-through 1/5 | tones | -0.143 [-0.288, -0.008] | 0.8664 |
| strong / csprng | look-through 1/5 | shortfall | +0.007 [+0.003, +0.013] | 0.3081 |
| strong / csprng | IPW (est. propensity) | tones | +1.312 [+1.226, +1.398] | 0.0072 |
| strong / csprng | IPW (est. propensity) | shortfall | -0.003 [-0.004, -0.001] | 0.0128 |
| strong / csprng | DR (est. propensity) | tones | +1.403 [+1.329, +1.479] | 0.0072 |
| strong / csprng | DR (est. propensity) | shortfall | -0.003 [-0.004, -0.001] | 0.0128 |
| strong / csprng | IPW (sensor propensity) | tones | +0.084 [-0.036, +0.199] | 1.0000 |
| strong / csprng | IPW (sensor propensity) | shortfall | -0.003 [-0.004, -0.001] | 0.0427 |
| strong / reactive lfsr | ideal (no blanking) | tones | -0.070 [-0.179, +0.031] | 1.0000 |
| strong / reactive lfsr | ideal (no blanking) | shortfall | -0.001 [-0.003, +0.002] | 1.0000 |
| strong / reactive lfsr | naive | tones | +1.289 [+1.208, +1.368] | 0.0072 |
| strong / reactive lfsr | naive | shortfall | -0.004 [-0.006, -0.003] | 0.0072 |
| strong / reactive lfsr | look-through 1/5 | tones | +0.145 [+0.003, +0.289] | 0.8664 |
| strong / reactive lfsr | look-through 1/5 | shortfall | +0.004 [-0.001, +0.010] | 1.0000 |
| strong / reactive lfsr | IPW (est. propensity) | tones | +1.177 [+1.092, +1.259] | 0.0072 |
| strong / reactive lfsr | IPW (est. propensity) | shortfall | -0.004 [-0.006, -0.003] | 0.0072 |
| strong / reactive lfsr | DR (est. propensity) | tones | +1.258 [+1.173, +1.340] | 0.0072 |
| strong / reactive lfsr | DR (est. propensity) | shortfall | -0.004 [-0.006, -0.003] | 0.0072 |
| strong / reactive lfsr | IPW (sensor propensity) | tones | +0.219 [+0.110, +0.325] | 0.0072 |
| strong / reactive lfsr | IPW (sensor propensity) | shortfall | -0.004 [-0.006, -0.003] | 0.0072 |
| typical / lfsr | ideal (no blanking) | tones | -1.279 [-1.815, -0.822] | 0.0072 |
| typical / lfsr | ideal (no blanking) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| typical / lfsr | naive | tones | +13.209 [+12.656, +13.678] | 0.0072 |
| typical / lfsr | naive | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| typical / lfsr | look-through 1/5 | tones | -0.425 [-0.996, +0.098] | 1.0000 |
| typical / lfsr | look-through 1/5 | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| typical / lfsr | IPW (est. propensity) | tones | +12.578 [+12.077, +13.015] | 0.0072 |
| typical / lfsr | IPW (est. propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| typical / lfsr | DR (est. propensity) | tones | +13.320 [+12.763, +13.791] | 0.0072 |
| typical / lfsr | DR (est. propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| typical / lfsr | IPW (sensor propensity) | tones | +9.390 [+8.794, +9.904] | 0.0072 |
| typical / lfsr | IPW (sensor propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| typical / markov | ideal (no blanking) | tones | -1.250 [-1.456, -1.051] | 0.0072 |
| typical / markov | ideal (no blanking) | shortfall | -0.003 [-0.007, -0.000] | 1.0000 |
| typical / markov | naive | tones | +1.777 [+1.639, +1.919] | 0.0072 |
| typical / markov | naive | shortfall | -0.005 [-0.008, -0.003] | 0.0572 |
| typical / markov | look-through 1/5 | tones | -0.088 [-0.260, +0.080] | 1.0000 |
| typical / markov | look-through 1/5 | shortfall | +0.004 [-0.001, +0.009] | 1.0000 |
| typical / markov | IPW (est. propensity) | tones | +1.648 [+1.500, +1.806] | 0.0072 |
| typical / markov | IPW (est. propensity) | shortfall | -0.005 [-0.008, -0.003] | 0.0572 |
| typical / markov | DR (est. propensity) | tones | +1.733 [+1.591, +1.881] | 0.0072 |
| typical / markov | DR (est. propensity) | shortfall | -0.005 [-0.008, -0.003] | 0.0572 |
| typical / markov | IPW (sensor propensity) | tones | +0.491 [+0.346, +0.637] | 0.0072 |
| typical / markov | IPW (sensor propensity) | shortfall | -0.005 [-0.008, -0.003] | 0.0572 |
| typical / csprng | ideal (no blanking) | tones | +0.078 [-0.055, +0.214] | 1.0000 |
| typical / csprng | ideal (no blanking) | shortfall | -0.004 [-0.008, -0.001] | 1.0000 |
| typical / csprng | naive | tones | +1.584 [+1.486, +1.680] | 0.0072 |
| typical / csprng | naive | shortfall | -0.006 [-0.010, -0.003] | 0.0427 |
| typical / csprng | look-through 1/5 | tones | -0.022 [-0.200, +0.173] | 1.0000 |
| typical / csprng | look-through 1/5 | shortfall | +0.003 [-0.003, +0.009] | 1.0000 |
| typical / csprng | IPW (est. propensity) | tones | +1.477 [+1.384, +1.571] | 0.0072 |
| typical / csprng | IPW (est. propensity) | shortfall | -0.006 [-0.010, -0.003] | 0.0427 |
| typical / csprng | DR (est. propensity) | tones | +1.535 [+1.442, +1.628] | 0.0072 |
| typical / csprng | DR (est. propensity) | shortfall | -0.006 [-0.010, -0.003] | 0.0427 |
| typical / csprng | IPW (sensor propensity) | tones | +0.455 [+0.330, +0.578] | 0.0072 |
| typical / csprng | IPW (sensor propensity) | shortfall | -0.006 [-0.010, -0.003] | 0.0427 |
| typical / reactive lfsr | ideal (no blanking) | tones | -0.011 [-0.153, +0.119] | 1.0000 |
| typical / reactive lfsr | ideal (no blanking) | shortfall | +0.003 [-0.001, +0.008] | 1.0000 |
| typical / reactive lfsr | naive | tones | +1.322 [+1.231, +1.412] | 0.0072 |
| typical / reactive lfsr | naive | shortfall | -0.004 [-0.007, -0.001] | 0.2193 |
| typical / reactive lfsr | look-through 1/5 | tones | -0.008 [-0.187, +0.160] | 1.0000 |
| typical / reactive lfsr | look-through 1/5 | shortfall | +0.009 [+0.002, +0.018] | 0.6072 |
| typical / reactive lfsr | IPW (est. propensity) | tones | +1.216 [+1.120, +1.311] | 0.0072 |
| typical / reactive lfsr | IPW (est. propensity) | shortfall | -0.004 [-0.007, -0.001] | 0.2193 |
| typical / reactive lfsr | DR (est. propensity) | tones | +1.294 [+1.205, +1.381] | 0.0072 |
| typical / reactive lfsr | DR (est. propensity) | shortfall | -0.004 [-0.007, -0.001] | 0.2193 |
| typical / reactive lfsr | IPW (sensor propensity) | tones | +0.283 [+0.199, +0.373] | 0.0072 |
| typical / reactive lfsr | IPW (sensor propensity) | shortfall | -0.004 [-0.007, -0.001] | 0.2193 |
| contested / lfsr | ideal (no blanking) | tones | +3.920 [+2.763, +5.141] | 0.0072 |
| contested / lfsr | ideal (no blanking) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| contested / lfsr | naive | tones | +8.581 [+7.397, +9.787] | 0.0072 |
| contested / lfsr | naive | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| contested / lfsr | look-through 1/5 | tones | +0.563 [-0.709, +1.850] | 1.0000 |
| contested / lfsr | look-through 1/5 | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| contested / lfsr | IPW (est. propensity) | tones | +8.485 [+7.315, +9.674] | 0.0072 |
| contested / lfsr | IPW (est. propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| contested / lfsr | DR (est. propensity) | tones | +8.543 [+7.362, +9.744] | 0.0072 |
| contested / lfsr | DR (est. propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| contested / lfsr | IPW (sensor propensity) | tones | +7.557 [+6.395, +8.733] | 0.0072 |
| contested / lfsr | IPW (sensor propensity) | shortfall | +0.000 [+0.000, +0.000] | 1.0000 |
| contested / markov | ideal (no blanking) | tones | -0.107 [-0.338, +0.140] | 1.0000 |
| contested / markov | ideal (no blanking) | shortfall | -0.010 [-0.018, -0.002] | 0.5576 |
| contested / markov | naive | tones | +1.732 [+1.548, +1.935] | 0.0072 |
| contested / markov | naive | shortfall | -0.015 [-0.022, -0.008] | 0.0072 |
| contested / markov | look-through 1/5 | tones | +0.009 [-0.262, +0.290] | 1.0000 |
| contested / markov | look-through 1/5 | shortfall | -0.003 [-0.013, +0.007] | 1.0000 |
| contested / markov | IPW (est. propensity) | tones | +1.638 [+1.452, +1.839] | 0.0072 |
| contested / markov | IPW (est. propensity) | shortfall | -0.015 [-0.022, -0.008] | 0.0072 |
| contested / markov | DR (est. propensity) | tones | +1.667 [+1.483, +1.870] | 0.0072 |
| contested / markov | DR (est. propensity) | shortfall | -0.015 [-0.022, -0.008] | 0.0072 |
| contested / markov | IPW (sensor propensity) | tones | +1.039 [+0.849, +1.246] | 0.0072 |
| contested / markov | IPW (sensor propensity) | shortfall | -0.015 [-0.022, -0.008] | 0.0072 |
| contested / csprng | ideal (no blanking) | tones | +0.072 [-0.142, +0.305] | 1.0000 |
| contested / csprng | ideal (no blanking) | shortfall | -0.006 [-0.016, +0.002] | 1.0000 |
| contested / csprng | naive | tones | +1.558 [+1.392, +1.746] | 0.0072 |
| contested / csprng | naive | shortfall | -0.013 [-0.022, -0.006] | 0.1269 |
| contested / csprng | look-through 1/5 | tones | -0.188 [-0.416, +0.042] | 1.0000 |
| contested / csprng | look-through 1/5 | shortfall | +0.004 [-0.006, +0.014] | 1.0000 |
| contested / csprng | IPW (est. propensity) | tones | +1.417 [+1.245, +1.610] | 0.0072 |
| contested / csprng | IPW (est. propensity) | shortfall | -0.013 [-0.022, -0.006] | 0.1269 |
| contested / csprng | DR (est. propensity) | tones | +1.474 [+1.308, +1.662] | 0.0072 |
| contested / csprng | DR (est. propensity) | shortfall | -0.013 [-0.022, -0.006] | 0.1269 |
| contested / csprng | IPW (sensor propensity) | tones | +0.868 [+0.694, +1.063] | 0.0072 |
| contested / csprng | IPW (sensor propensity) | shortfall | -0.013 [-0.022, -0.006] | 0.1269 |
| contested / reactive lfsr | ideal (no blanking) | tones | +0.043 [-0.111, +0.200] | 1.0000 |
| contested / reactive lfsr | ideal (no blanking) | shortfall | +0.005 [-0.002, +0.012] | 1.0000 |
| contested / reactive lfsr | naive | tones | +1.357 [+1.229, +1.491] | 0.0072 |
| contested / reactive lfsr | naive | shortfall | -0.008 [-0.013, -0.004] | 0.0504 |
| contested / reactive lfsr | look-through 1/5 | tones | -0.102 [-0.318, +0.125] | 1.0000 |
| contested / reactive lfsr | look-through 1/5 | shortfall | +0.017 [+0.007, +0.028] | 0.0572 |
| contested / reactive lfsr | IPW (est. propensity) | tones | +1.233 [+1.107, +1.371] | 0.0072 |
| contested / reactive lfsr | IPW (est. propensity) | shortfall | -0.008 [-0.013, -0.004] | 0.0504 |
| contested / reactive lfsr | DR (est. propensity) | tones | +1.286 [+1.155, +1.425] | 0.0072 |
| contested / reactive lfsr | DR (est. propensity) | shortfall | -0.008 [-0.013, -0.004] | 0.0504 |
| contested / reactive lfsr | IPW (sensor propensity) | tones | +0.655 [+0.526, +0.791] | 0.0072 |
| contested / reactive lfsr | IPW (sensor propensity) | shortfall | -0.008 [-0.013, -0.004] | 0.0504 |
