# Phase 1 CPU and TLS baseline

Throughput and latency percentiles are means of the per-run metrics. Throughput intervals use Student’s t distribution across runs. Paired speedups and their 95% intervals use the logarithm of each same-round throughput ratio.

CPU time sums the benchmark workers’ CPU clocks. Latency measures work from the start of each request. The `include_rng` CSV field indicates whether the operation generates fresh ephemeral keys or KEM coins inside the timed scope.

| Group | Scope | Backend | Workers | Batch | Runs | Throughput/s [95% CI] | CPU µs/request | p50 µs | p95 µs | p99 µs | Runs within limits | Timeouts |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | openssl_avx2 | 1 | 1 | 7 | 91454.6 [91279.5, 91629.6] | 9.84 | 9.69 | 9.87 | 11.36 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | openssl_generic | 1 | 1 | 7 | 82260.3 [77840.8, 86679.8] | 11.10 | 10.66 | 11.67 | 17.97 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_shared_secret | openssl_avx2 | 1 | 1 | 7 | 31152.9 [30733.6, 31572.2] | 30.85 | 29.45 | 36.62 | 48.50 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_shared_secret | openssl_generic | 1 | 1 | 7 | 29001.9 [27728.6, 30275.1] | 32.96 | 31.51 | 40.07 | 47.41 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | liboqs_native | 1 | 1 | 7 | 17481.4 [15327.5, 19635.3] | 56.73 | 47.53 | 102.05 | 128.38 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | openssl_avx2 | 1 | 1 | 7 | 13027.2 [11916.9, 14137.5] | 75.60 | 66.67 | 113.41 | 143.10 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | openssl_generic | 1 | 1 | 7 | 12910.5 [12362.6, 13458.5] | 76.03 | 69.92 | 103.94 | 138.82 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | liboqs_native | 1 | 1 | 7 | 111600.8 [105213.5, 117988.0] | 7.46 | 7.03 | 9.07 | 12.31 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | openssl_avx2 | 1 | 1 | 7 | 51159.7 [49409.3, 52910.1] | 18.38 | 17.73 | 20.13 | 26.68 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | openssl_generic | 1 | 1 | 7 | 49783.4 [48402.8, 51164.0] | 18.62 | 17.74 | 19.81 | 32.51 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | liboqs_native | 1 | 1 | 7 | 141104.7 [122866.7, 159342.7] | 5.85 | 5.22 | 7.02 | 15.65 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | openssl_avx2 | 1 | 1 | 7 | 40912.7 [38743.9, 43081.6] | 23.27 | 21.60 | 29.56 | 42.34 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | openssl_generic | 1 | 1 | 7 | 40772.0 [40311.3, 41232.7] | 23.21 | 22.05 | 27.79 | 37.58 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | liboqs_native | 1 | 1 | 7 | 52364.6 [50559.6, 54169.6] | 18.16 | 17.49 | 18.86 | 27.71 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | openssl_avx2 | 1 | 1 | 7 | 15628.9 [15419.1, 15838.7] | 63.01 | 60.21 | 76.32 | 101.06 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | openssl_generic | 1 | 1 | 7 | 14869.7 [13968.8, 15770.5] | 66.29 | 61.10 | 90.52 | 117.58 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | liboqs_native | 1 | 1 | 7 | 127467.5 [103333.0, 151602.0] | 6.69 | 5.63 | 10.48 | 22.84 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | openssl_avx2 | 1 | 1 | 7 | 37036.4 [36153.1, 37919.8] | 25.71 | 24.26 | 30.84 | 46.56 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | openssl_generic | 1 | 1 | 7 | 33998.9 [28926.0, 39071.8] | 29.04 | 28.22 | 37.98 | 66.24 | 7 | 0 |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | openssl_avx2 | 1 | 1 | 7 | 2350.8 [2182.6, 2519.0] | 427.21 | 413.17 | 539.18 | 565.56 | 7 | 0 |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | openssl_generic | 1 | 1 | 7 | 2213.4 [2125.9, 2300.9] | 452.80 | 440.25 | 559.98 | 584.92 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | openssl_avx2 | 1 | 8 | 7 | 90276.7 [87392.8, 93160.6] | 9.96 | 9.67 | 10.77 | 13.83 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | openssl_generic | 1 | 8 | 7 | 84266.2 [83533.1, 84999.3] | 10.76 | 10.65 | 10.73 | 11.63 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_shared_secret | openssl_avx2 | 1 | 8 | 7 | 31326.9 [30833.0, 31820.7] | 30.75 | 29.36 | 35.48 | 50.55 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_shared_secret | openssl_generic | 1 | 8 | 7 | 30061.0 [29520.5, 30601.4] | 32.09 | 31.49 | 34.31 | 39.08 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | liboqs_native | 1 | 8 | 7 | 18692.2 [16952.5, 20431.8] | 50.68 | 47.04 | 67.61 | 91.59 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | openssl_avx2 | 1 | 8 | 7 | 13305.4 [12267.4, 14343.5] | 74.25 | 66.21 | 107.10 | 151.63 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | openssl_generic | 1 | 8 | 7 | 12255.3 [11220.7, 13289.9] | 80.83 | 70.63 | 121.03 | 182.88 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | liboqs_native | 1 | 8 | 7 | 110930.1 [102939.8, 118920.4] | 7.59 | 7.04 | 7.72 | 14.91 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | openssl_avx2 | 1 | 8 | 7 | 51741.1 [49564.5, 53917.7] | 18.27 | 17.71 | 18.88 | 27.12 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | openssl_generic | 1 | 8 | 7 | 51272.0 [49733.5, 52810.5] | 18.30 | 17.71 | 18.42 | 27.70 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | liboqs_native | 1 | 8 | 7 | 157593.4 [156672.2, 158514.6] | 5.25 | 5.16 | 5.42 | 5.55 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | openssl_avx2 | 1 | 8 | 7 | 40275.4 [38191.8, 42359.1] | 23.53 | 21.51 | 32.54 | 48.85 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | openssl_generic | 1 | 8 | 7 | 39071.4 [36560.6, 41582.2] | 24.31 | 22.52 | 32.32 | 45.22 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | liboqs_native | 1 | 8 | 7 | 51426.1 [48813.1, 54039.2] | 18.53 | 17.47 | 22.62 | 27.72 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | openssl_avx2 | 1 | 8 | 7 | 15021.2 [13773.3, 16269.1] | 65.98 | 60.13 | 86.03 | 102.85 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | openssl_generic | 1 | 8 | 7 | 15422.1 [14924.8, 15919.4] | 63.70 | 60.99 | 75.04 | 92.88 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | liboqs_native | 1 | 8 | 7 | 133334.2 [113957.2, 152711.2] | 6.58 | 5.62 | 8.40 | 22.28 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | openssl_avx2 | 1 | 8 | 7 | 36062.9 [32421.6, 39704.3] | 26.87 | 24.25 | 40.52 | 52.22 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | openssl_generic | 1 | 8 | 7 | 35534.3 [32133.8, 38934.8] | 27.19 | 24.70 | 33.80 | 65.28 | 7 | 0 |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | openssl_avx2 | 1 | 8 | 7 | 2339.1 [2150.1, 2528.1] | 430.45 | 405.08 | 565.45 | 610.81 | 7 | 0 |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | openssl_generic | 1 | 8 | 7 | 2147.1 [1902.9, 2391.4] | 472.43 | 444.43 | 609.55 | 659.04 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | openssl_avx2 | 2 | 1 | 7 | 123706.1 [114108.0, 133304.2] | 12.07 | 9.93 | 24.24 | 36.34 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | openssl_generic | 2 | 1 | 7 | 118445.3 [105413.9, 131476.8] | 12.75 | 10.72 | 21.32 | 32.19 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_shared_secret | openssl_avx2 | 2 | 1 | 7 | 56852.1 [53401.3, 60302.8] | 32.00 | 30.09 | 42.71 | 49.37 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_shared_secret | openssl_generic | 2 | 1 | 7 | 49054.0 [43929.2, 54178.8] | 36.39 | 32.42 | 49.18 | 62.25 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | liboqs_native | 2 | 1 | 7 | 33843.3 [30440.4, 37246.2] | 55.41 | 47.68 | 83.05 | 104.16 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | openssl_avx2 | 2 | 1 | 7 | 25718.4 [24661.1, 26775.7] | 72.95 | 67.04 | 99.64 | 121.08 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | openssl_generic | 2 | 1 | 7 | 24337.1 [23226.6, 25447.5] | 79.15 | 71.00 | 114.64 | 127.40 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | liboqs_native | 2 | 1 | 7 | 169417.5 [149048.5, 189786.5] | 7.75 | 7.18 | 9.95 | 13.63 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | openssl_avx2 | 2 | 1 | 7 | 88608.4 [80827.1, 96389.7] | 19.84 | 17.86 | 25.75 | 33.33 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | openssl_generic | 2 | 1 | 7 | 87415.4 [83814.9, 91016.0] | 18.74 | 17.82 | 22.41 | 28.08 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | liboqs_native | 2 | 1 | 7 | 179308.2 [159422.9, 199193.6] | 6.66 | 5.55 | 10.52 | 12.48 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | openssl_avx2 | 2 | 1 | 7 | 70624.7 [66962.2, 74287.1] | 23.35 | 21.66 | 32.20 | 37.67 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | openssl_generic | 2 | 1 | 7 | 71686.5 [67596.4, 75776.6] | 23.38 | 22.12 | 30.45 | 36.48 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | liboqs_native | 2 | 1 | 7 | 82543.7 [71050.6, 94036.8] | 19.37 | 18.00 | 24.35 | 35.63 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | openssl_avx2 | 2 | 1 | 7 | 25807.3 [22937.8, 28676.8] | 71.51 | 60.71 | 119.06 | 151.55 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | openssl_generic | 2 | 1 | 7 | 27602.2 [25509.3, 29695.2] | 67.50 | 61.26 | 97.82 | 119.42 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | liboqs_native | 2 | 1 | 7 | 193765.3 [168983.1, 218547.4] | 6.96 | 5.85 | 10.78 | 14.03 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | openssl_avx2 | 2 | 1 | 7 | 67437.9 [63557.0, 71318.9] | 25.94 | 24.48 | 33.40 | 41.68 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | openssl_generic | 2 | 1 | 7 | 62951.7 [57029.5, 68874.0] | 27.48 | 25.05 | 40.29 | 55.28 | 7 | 0 |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | openssl_avx2 | 2 | 1 | 7 | 4555.5 [4461.2, 4649.8] | 430.62 | 417.80 | 530.90 | 561.07 | 7 | 0 |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | openssl_generic | 2 | 1 | 7 | 4157.9 [4060.8, 4255.1] | 470.17 | 461.51 | 585.15 | 631.17 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | openssl_avx2 | 2 | 8 | 7 | 121255.2 [108259.4, 134251.1] | 11.91 | 9.70 | 21.58 | 37.75 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | openssl_generic | 2 | 8 | 7 | 122626.5 [117072.1, 128180.9] | 12.13 | 10.75 | 18.92 | 28.33 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_shared_secret | openssl_avx2 | 2 | 8 | 7 | 54150.1 [46862.5, 61437.8] | 32.93 | 29.91 | 42.62 | 63.93 | 7 | 0 |
| SecP256r1MLKEM768 | ecdhe_shared_secret | openssl_generic | 2 | 8 | 7 | 51590.6 [47686.7, 55494.5] | 34.91 | 32.19 | 49.01 | 64.75 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | liboqs_native | 2 | 8 | 7 | 34281.6 [32450.2, 36113.1] | 52.80 | 47.96 | 79.69 | 88.05 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | openssl_avx2 | 2 | 8 | 7 | 25629.6 [23526.8, 27732.4] | 72.93 | 66.81 | 99.36 | 118.17 | 7 | 0 |
| SecP256r1MLKEM768 | hybrid_server_complete | openssl_generic | 2 | 8 | 7 | 23187.8 [22131.9, 24243.7] | 79.38 | 71.20 | 114.75 | 143.99 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | liboqs_native | 2 | 8 | 7 | 151798.7 [141400.9, 162196.6] | 8.47 | 7.18 | 15.58 | 24.40 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | openssl_avx2 | 2 | 8 | 7 | 91942.0 [86127.6, 97756.4] | 18.60 | 17.81 | 21.55 | 26.05 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_decaps | openssl_generic | 2 | 8 | 7 | 83138.4 [75088.1, 91188.7] | 19.73 | 17.83 | 24.88 | 44.46 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | liboqs_native | 2 | 8 | 7 | 196821.7 [161769.8, 231873.6] | 6.29 | 5.38 | 9.70 | 14.72 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | openssl_avx2 | 2 | 8 | 7 | 74241.2 [70968.1, 77514.3] | 23.24 | 21.55 | 30.87 | 39.41 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_client_keygen | openssl_generic | 2 | 8 | 7 | 68990.7 [59283.0, 78698.5] | 24.87 | 22.06 | 37.07 | 59.59 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | liboqs_native | 2 | 8 | 7 | 90198.8 [84234.8, 96162.7] | 18.32 | 17.70 | 21.34 | 24.20 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | openssl_avx2 | 2 | 8 | 7 | 28413.2 [26569.6, 30256.8] | 65.26 | 60.38 | 90.35 | 104.14 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_complete_exchange | openssl_generic | 2 | 8 | 7 | 28270.6 [25932.4, 30608.8] | 65.62 | 61.30 | 88.12 | 101.09 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | liboqs_native | 2 | 8 | 7 | 204665.9 [177562.6, 231769.1] | 6.23 | 5.75 | 8.53 | 10.86 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | openssl_avx2 | 2 | 8 | 7 | 69144.7 [67416.5, 70872.9] | 25.87 | 24.49 | 32.71 | 40.51 | 7 | 0 |
| SecP256r1MLKEM768 | mlkem_server_encaps | openssl_generic | 2 | 8 | 7 | 65683.0 [60667.4, 70698.5] | 27.54 | 24.88 | 38.49 | 58.36 | 7 | 0 |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | openssl_avx2 | 2 | 8 | 7 | 4538.8 [4391.7, 4685.9] | 422.94 | 415.49 | 529.04 | 553.60 | 7 | 0 |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | openssl_generic | 2 | 8 | 7 | 4303.5 [4230.4, 4376.6] | 452.53 | 448.57 | 526.82 | 547.02 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | openssl_avx2 | 1 | 1 | 7 | 2472.7 [2431.2, 2514.2] | 405.06 | 397.15 | 445.62 | 466.65 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | openssl_generic | 1 | 1 | 7 | 2447.2 [2364.5, 2529.8] | 409.65 | 401.06 | 454.84 | 479.67 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | openssl_avx2 | 1 | 1 | 7 | 2434.9 [2363.2, 2506.6] | 411.46 | 403.51 | 447.96 | 527.15 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | openssl_generic | 1 | 1 | 7 | 2396.5 [2307.8, 2485.3] | 417.92 | 408.85 | 453.68 | 526.89 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | liboqs_native | 1 | 1 | 7 | 1207.0 [1196.4, 1217.5] | 830.32 | 818.97 | 876.49 | 941.48 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | openssl_avx2 | 1 | 1 | 7 | 1151.4 [1135.3, 1167.6] | 871.40 | 856.43 | 971.13 | 1054.20 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | openssl_generic | 1 | 1 | 7 | 1154.8 [1142.2, 1167.4] | 868.11 | 857.90 | 920.71 | 998.49 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | liboqs_native | 1 | 1 | 7 | 89495.0 [85771.8, 93218.1] | 10.16 | 9.38 | 11.49 | 22.69 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | openssl_avx2 | 1 | 1 | 7 | 39222.0 [37518.8, 40925.2] | 24.10 | 23.15 | 26.78 | 35.14 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | openssl_generic | 1 | 1 | 7 | 39200.3 [36824.6, 41576.0] | 24.44 | 23.20 | 29.03 | 42.46 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | liboqs_native | 1 | 1 | 7 | 121352.0 [117033.2, 125670.9] | 7.09 | 6.86 | 8.04 | 8.72 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | openssl_avx2 | 1 | 1 | 7 | 28394.4 [27621.6, 29167.3] | 34.00 | 32.81 | 37.89 | 47.43 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | openssl_generic | 1 | 1 | 7 | 27131.2 [26302.9, 27959.6] | 35.59 | 33.33 | 44.01 | 61.89 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | liboqs_native | 1 | 1 | 7 | 38911.1 [38140.7, 39681.5] | 24.76 | 23.40 | 29.20 | 39.97 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | openssl_avx2 | 1 | 1 | 7 | 10918.1 [10738.8, 11097.5] | 90.79 | 86.32 | 111.26 | 131.05 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | openssl_generic | 1 | 1 | 7 | 10578.2 [9907.0, 11249.4] | 94.34 | 87.56 | 128.52 | 142.48 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | liboqs_native | 1 | 1 | 7 | 107830.0 [106999.4, 108660.7] | 8.14 | 7.53 | 8.74 | 17.55 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | openssl_avx2 | 1 | 1 | 7 | 26275.5 [25387.2, 27163.8] | 36.95 | 35.91 | 41.79 | 47.07 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | openssl_generic | 1 | 1 | 7 | 25563.0 [24401.1, 26724.9] | 37.97 | 36.24 | 43.26 | 60.30 | 7 | 0 |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | openssl_avx2 | 1 | 1 | 7 | 486.2 [477.4, 495.0] | 2066.33 | 2026.19 | 2222.46 | 2402.04 | 7 | 0 |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | openssl_generic | 1 | 1 | 7 | 470.2 [460.2, 480.2] | 2136.77 | 2090.20 | 2365.37 | 2538.30 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | openssl_avx2 | 1 | 8 | 7 | 2434.1 [2374.8, 2493.4] | 411.32 | 399.60 | 470.89 | 513.14 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | openssl_generic | 1 | 8 | 7 | 2415.4 [2356.5, 2474.3] | 414.72 | 402.81 | 462.51 | 491.25 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | openssl_avx2 | 1 | 8 | 7 | 2393.6 [2345.9, 2441.3] | 418.64 | 409.05 | 472.36 | 512.52 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | openssl_generic | 1 | 8 | 7 | 2440.9 [2392.7, 2489.1] | 410.43 | 403.85 | 439.98 | 469.88 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | liboqs_native | 1 | 8 | 7 | 1199.1 [1179.0, 1219.2] | 836.91 | 821.58 | 910.04 | 951.00 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | openssl_avx2 | 1 | 8 | 7 | 1147.3 [1113.3, 1181.3] | 875.92 | 859.90 | 948.78 | 1022.62 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | openssl_generic | 1 | 8 | 7 | 1133.1 [1088.7, 1177.5] | 887.45 | 868.92 | 970.61 | 1036.73 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | liboqs_native | 1 | 8 | 7 | 89724.1 [88299.5, 91148.6] | 10.09 | 9.37 | 10.32 | 22.12 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | openssl_avx2 | 1 | 8 | 7 | 38190.3 [36969.1, 39411.6] | 24.88 | 23.21 | 32.63 | 41.71 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | openssl_generic | 1 | 8 | 7 | 38665.7 [37279.5, 40051.9] | 24.56 | 23.21 | 28.53 | 43.39 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | liboqs_native | 1 | 8 | 7 | 124482.6 [122334.6, 126630.6] | 6.88 | 6.72 | 7.19 | 7.55 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | openssl_avx2 | 1 | 8 | 7 | 28459.8 [27657.0, 29262.6] | 33.85 | 32.66 | 38.66 | 47.14 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | openssl_generic | 1 | 8 | 7 | 27876.0 [27031.1, 28720.8] | 34.59 | 33.23 | 39.05 | 49.44 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | liboqs_native | 1 | 8 | 7 | 37778.0 [34741.8, 40814.2] | 25.49 | 23.39 | 31.87 | 41.02 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | openssl_avx2 | 1 | 8 | 7 | 10552.6 [9901.9, 11203.2] | 94.38 | 86.48 | 125.44 | 148.28 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | openssl_generic | 1 | 8 | 7 | 10726.5 [10474.9, 10978.1] | 92.33 | 86.97 | 114.34 | 129.52 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | liboqs_native | 1 | 8 | 7 | 107440.8 [96845.9, 118035.7] | 8.23 | 7.51 | 10.89 | 16.93 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | openssl_avx2 | 1 | 8 | 7 | 24393.1 [22391.5, 26394.7] | 40.12 | 36.00 | 53.92 | 63.99 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | openssl_generic | 1 | 8 | 7 | 24134.6 [21584.6, 26684.6] | 40.81 | 36.37 | 53.47 | 66.75 | 7 | 0 |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | openssl_avx2 | 1 | 8 | 7 | 468.1 [442.4, 493.8] | 2154.75 | 2122.34 | 2391.29 | 2491.97 | 7 | 0 |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | openssl_generic | 1 | 8 | 7 | 442.2 [435.7, 448.6] | 2275.37 | 2232.04 | 2519.87 | 2692.65 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | openssl_avx2 | 2 | 1 | 7 | 4572.2 [4489.1, 4655.3] | 431.35 | 408.93 | 531.51 | 621.76 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | openssl_generic | 2 | 1 | 7 | 4634.6 [4599.1, 4670.1] | 423.88 | 407.39 | 528.16 | 595.20 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | openssl_avx2 | 2 | 1 | 7 | 4418.2 [4090.6, 4745.8] | 448.06 | 419.13 | 579.84 | 648.24 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | openssl_generic | 2 | 1 | 7 | 4366.5 [3859.0, 4873.9] | 457.16 | 442.98 | 575.26 | 625.45 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | liboqs_native | 2 | 1 | 7 | 2267.0 [2238.9, 2295.1] | 875.90 | 842.90 | 1069.41 | 1155.81 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | openssl_avx2 | 2 | 1 | 7 | 2133.7 [2070.6, 2196.9] | 931.08 | 885.19 | 1145.91 | 1226.61 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | openssl_generic | 2 | 1 | 7 | 2152.9 [2062.2, 2243.6] | 924.59 | 890.97 | 1086.37 | 1133.02 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | liboqs_native | 2 | 1 | 7 | 136470.7 [107795.2, 165146.3] | 10.25 | 9.68 | 12.89 | 15.80 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | openssl_avx2 | 2 | 1 | 7 | 65583.5 [55786.0, 75380.9] | 27.18 | 23.29 | 42.96 | 75.33 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | openssl_generic | 2 | 1 | 7 | 67258.7 [58472.5, 76044.8] | 26.28 | 23.24 | 39.49 | 54.33 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | liboqs_native | 2 | 1 | 7 | 154931.7 [130278.8, 179584.5] | 8.36 | 6.94 | 13.69 | 19.53 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | openssl_avx2 | 2 | 1 | 7 | 48033.8 [42856.8, 53210.8] | 36.87 | 33.70 | 48.42 | 77.26 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | openssl_generic | 2 | 1 | 7 | 48474.5 [44696.5, 52252.4] | 37.13 | 33.58 | 51.79 | 73.73 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | liboqs_native | 2 | 1 | 7 | 66526.9 [57955.7, 75098.1] | 26.29 | 23.49 | 36.43 | 62.50 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | openssl_avx2 | 2 | 1 | 7 | 19231.4 [18395.5, 20067.4] | 99.77 | 86.62 | 153.29 | 190.05 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | openssl_generic | 2 | 1 | 7 | 19343.6 [18093.2, 20594.0] | 99.20 | 88.04 | 141.45 | 186.53 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | liboqs_native | 2 | 1 | 7 | 173289.9 [138913.2, 207666.6] | 8.82 | 7.82 | 11.77 | 15.58 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | openssl_avx2 | 2 | 1 | 7 | 43516.3 [39674.3, 47358.3] | 42.94 | 36.35 | 66.20 | 100.92 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | openssl_generic | 2 | 1 | 7 | 45557.6 [41495.1, 49620.1] | 40.35 | 36.56 | 59.34 | 82.94 | 7 | 0 |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | openssl_avx2 | 2 | 1 | 7 | 922.9 [915.4, 930.4] | 2140.33 | 2074.88 | 2393.69 | 2565.27 | 7 | 0 |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | openssl_generic | 2 | 1 | 7 | 902.2 [884.5, 920.0] | 2197.46 | 2112.22 | 2501.06 | 2711.91 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | openssl_avx2 | 2 | 8 | 7 | 4418.7 [4284.3, 4553.1] | 432.14 | 412.46 | 559.11 | 619.93 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | openssl_generic | 2 | 8 | 7 | 4507.1 [4384.3, 4629.9] | 425.24 | 406.77 | 519.62 | 563.89 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | openssl_avx2 | 2 | 8 | 7 | 4546.0 [4344.8, 4747.2] | 424.39 | 407.15 | 507.14 | 559.99 | 7 | 0 |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | openssl_generic | 2 | 8 | 7 | 4493.7 [4400.1, 4587.3] | 427.54 | 407.29 | 523.94 | 574.61 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | liboqs_native | 2 | 8 | 7 | 2191.4 [2063.0, 2319.7] | 883.72 | 843.59 | 1063.69 | 1117.33 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | openssl_avx2 | 2 | 8 | 7 | 2084.9 [1994.7, 2175.0] | 927.39 | 875.77 | 1149.69 | 1207.42 | 7 | 0 |
| SecP384r1MLKEM1024 | hybrid_server_complete | openssl_generic | 2 | 8 | 7 | 2117.4 [2075.0, 2159.9] | 914.81 | 879.10 | 1082.63 | 1219.26 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | liboqs_native | 2 | 8 | 7 | 129359.3 [109645.5, 149073.1] | 11.07 | 9.56 | 13.67 | 28.58 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | openssl_avx2 | 2 | 8 | 7 | 74494.1 [69177.1, 79811.1] | 24.21 | 23.20 | 28.37 | 32.36 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_decaps | openssl_generic | 2 | 8 | 7 | 61582.9 [48824.5, 74341.3] | 27.77 | 26.30 | 37.85 | 47.14 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | liboqs_native | 2 | 8 | 7 | 199726.6 [169303.6, 230149.7] | 7.12 | 6.71 | 8.43 | 10.96 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | openssl_avx2 | 2 | 8 | 7 | 48165.1 [42792.0, 53538.3] | 36.48 | 32.90 | 50.33 | 77.62 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_client_keygen | openssl_generic | 2 | 8 | 7 | 47338.4 [42037.1, 52639.7] | 37.54 | 33.42 | 57.16 | 79.55 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | liboqs_native | 2 | 8 | 7 | 70627.5 [67762.8, 73492.1] | 24.67 | 23.19 | 30.02 | 39.32 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | openssl_avx2 | 2 | 8 | 7 | 19513.8 [17532.9, 21494.7] | 97.25 | 92.31 | 127.40 | 153.45 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | openssl_generic | 2 | 8 | 7 | 19539.0 [17363.6, 21714.3] | 95.67 | 87.49 | 134.76 | 155.26 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | liboqs_native | 2 | 8 | 7 | 161269.4 [140727.4, 181811.4] | 8.66 | 7.69 | 11.73 | 20.26 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | openssl_avx2 | 2 | 8 | 7 | 47079.7 [43536.9, 50622.5] | 38.77 | 36.10 | 50.34 | 64.76 | 7 | 0 |
| SecP384r1MLKEM1024 | mlkem_server_encaps | openssl_generic | 2 | 8 | 7 | 45546.2 [41988.9, 49103.6] | 39.38 | 36.59 | 51.61 | 66.10 | 7 | 0 |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | openssl_avx2 | 2 | 8 | 7 | 929.3 [899.8, 958.9] | 2112.47 | 2067.92 | 2308.08 | 2466.25 | 7 | 0 |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | openssl_generic | 2 | 8 | 7 | 924.1 [893.2, 955.1] | 2141.93 | 2087.03 | 2366.64 | 2533.58 | 7 | 0 |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | openssl_avx2 | 1 | 1 | 7 | 52034.0 [46302.9, 57765.2] | 17.99 | 15.58 | 27.25 | 60.19 | 7 | 0 |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | openssl_generic | 1 | 1 | 7 | 56863.6 [53898.6, 59828.6] | 16.49 | 15.27 | 18.00 | 37.77 | 7 | 0 |
| X25519MLKEM768 | ecdhe_shared_secret | openssl_avx2 | 1 | 1 | 7 | 44539.5 [40707.1, 48371.8] | 21.41 | 19.85 | 25.39 | 45.34 | 7 | 0 |
| X25519MLKEM768 | ecdhe_shared_secret | openssl_generic | 1 | 1 | 7 | 45362.9 [42759.3, 47966.6] | 20.83 | 19.62 | 24.04 | 39.03 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | liboqs_native | 1 | 1 | 7 | 21736.8 [20698.3, 22775.3] | 44.29 | 40.58 | 60.66 | 84.21 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | openssl_avx2 | 1 | 1 | 7 | 14436.9 [13431.5, 15442.3] | 68.06 | 59.61 | 112.69 | 135.58 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | openssl_generic | 1 | 1 | 7 | 14706.9 [14089.2, 15324.5] | 66.29 | 61.03 | 90.02 | 104.70 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | liboqs_native | 1 | 1 | 7 | 100620.0 [90238.2, 111001.8] | 8.34 | 7.18 | 8.99 | 29.07 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | openssl_avx2 | 1 | 1 | 7 | 47186.3 [42625.0, 51747.5] | 19.99 | 18.73 | 21.77 | 40.93 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | openssl_generic | 1 | 1 | 7 | 48186.8 [44372.4, 52001.2] | 19.36 | 18.32 | 22.58 | 42.71 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | liboqs_native | 1 | 1 | 7 | 147573.6 [137806.4, 157340.7] | 5.52 | 5.32 | 6.28 | 6.49 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | openssl_avx2 | 1 | 1 | 7 | 38234.1 [33861.9, 42606.3] | 25.13 | 22.75 | 36.71 | 51.88 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | openssl_generic | 1 | 1 | 7 | 39446.7 [37071.7, 41821.7] | 23.95 | 22.23 | 28.55 | 51.26 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | liboqs_native | 1 | 1 | 7 | 50830.6 [47697.2, 53964.0] | 18.52 | 17.85 | 21.17 | 27.41 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | openssl_avx2 | 1 | 1 | 7 | 14410.7 [13085.2, 15736.2] | 68.91 | 63.69 | 89.52 | 112.15 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | openssl_generic | 1 | 1 | 7 | 14742.9 [14269.6, 15216.2] | 66.89 | 61.76 | 94.38 | 112.43 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | liboqs_native | 1 | 1 | 7 | 138817.5 [130375.2, 147259.7] | 6.04 | 5.77 | 6.37 | 9.99 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | openssl_avx2 | 1 | 1 | 7 | 32977.6 [28280.7, 37674.6] | 29.57 | 27.41 | 44.06 | 52.96 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | openssl_generic | 1 | 1 | 7 | 34491.9 [31614.6, 37369.2] | 27.80 | 25.02 | 37.13 | 71.77 | 7 | 0 |
| X25519MLKEM768 | tls13_memory_bio_verified | openssl_avx2 | 1 | 1 | 7 | 2306.2 [2189.5, 2422.9] | 433.13 | 430.85 | 521.84 | 557.60 | 7 | 0 |
| X25519MLKEM768 | tls13_memory_bio_verified | openssl_generic | 1 | 1 | 7 | 2114.2 [2057.1, 2171.3] | 471.15 | 473.75 | 564.80 | 596.64 | 7 | 0 |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | openssl_avx2 | 1 | 8 | 7 | 56693.8 [51115.4, 62272.3] | 16.67 | 14.80 | 20.12 | 48.77 | 7 | 0 |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | openssl_generic | 1 | 8 | 7 | 55444.4 [48407.6, 62481.1] | 17.24 | 15.17 | 28.42 | 43.40 | 7 | 0 |
| X25519MLKEM768 | ecdhe_shared_secret | openssl_avx2 | 1 | 8 | 7 | 47299.9 [45480.8, 49118.9] | 19.61 | 18.90 | 22.51 | 28.55 | 7 | 0 |
| X25519MLKEM768 | ecdhe_shared_secret | openssl_generic | 1 | 8 | 7 | 46278.9 [43577.3, 48980.4] | 20.54 | 19.45 | 23.30 | 38.43 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | liboqs_native | 1 | 8 | 7 | 21800.1 [20315.2, 23285.0] | 44.15 | 40.42 | 63.34 | 97.58 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | openssl_avx2 | 1 | 8 | 7 | 15937.6 [15667.3, 16207.9] | 61.54 | 59.32 | 73.16 | 86.07 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | openssl_generic | 1 | 8 | 7 | 15030.7 [14271.2, 15790.1] | 65.29 | 60.89 | 84.93 | 112.19 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | liboqs_native | 1 | 8 | 7 | 111246.8 [105940.6, 116553.0] | 7.35 | 7.05 | 8.51 | 10.72 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | openssl_avx2 | 1 | 8 | 7 | 49733.6 [46033.1, 53434.2] | 18.98 | 17.81 | 22.43 | 32.32 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | openssl_generic | 1 | 8 | 7 | 48619.7 [45879.7, 51359.7] | 19.37 | 17.80 | 22.33 | 45.99 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | liboqs_native | 1 | 8 | 7 | 153337.8 [144817.4, 161858.2] | 5.41 | 5.17 | 5.61 | 8.79 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | openssl_avx2 | 1 | 8 | 7 | 38760.4 [34869.8, 42650.9] | 24.15 | 21.50 | 36.26 | 59.04 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | openssl_generic | 1 | 8 | 7 | 38262.3 [35354.2, 41170.4] | 24.80 | 22.05 | 34.82 | 65.12 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | liboqs_native | 1 | 8 | 7 | 51206.0 [49529.4, 52882.7] | 18.51 | 17.51 | 21.98 | 32.24 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | openssl_avx2 | 1 | 8 | 7 | 14985.8 [14213.3, 15758.3] | 65.73 | 60.26 | 95.13 | 121.05 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | openssl_generic | 1 | 8 | 7 | 14371.3 [13818.3, 14924.2] | 68.27 | 61.27 | 100.04 | 123.62 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | liboqs_native | 1 | 8 | 7 | 140897.3 [134291.9, 147502.7] | 5.91 | 5.64 | 6.42 | 9.47 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | openssl_avx2 | 1 | 8 | 7 | 37262.4 [35499.8, 39024.9] | 25.56 | 24.26 | 33.12 | 40.74 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | openssl_generic | 1 | 8 | 7 | 36598.3 [35244.2, 37952.4] | 26.00 | 24.70 | 31.18 | 44.27 | 7 | 0 |
| X25519MLKEM768 | tls13_memory_bio_verified | openssl_avx2 | 1 | 8 | 7 | 2452.8 [2245.0, 2660.7] | 409.64 | 386.07 | 538.96 | 596.29 | 7 | 0 |
| X25519MLKEM768 | tls13_memory_bio_verified | openssl_generic | 1 | 8 | 7 | 2345.0 [2249.1, 2440.8] | 426.21 | 401.78 | 546.36 | 631.03 | 7 | 0 |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | openssl_avx2 | 2 | 1 | 7 | 102391.4 [97884.6, 106898.2] | 15.46 | 14.81 | 18.28 | 23.45 | 7 | 0 |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | openssl_generic | 2 | 1 | 7 | 93538.8 [82456.7, 104621.0] | 17.39 | 16.21 | 23.76 | 34.75 | 7 | 0 |
| X25519MLKEM768 | ecdhe_shared_secret | openssl_avx2 | 2 | 1 | 7 | 81788.8 [73110.1, 90467.6] | 21.64 | 19.96 | 26.74 | 36.60 | 7 | 0 |
| X25519MLKEM768 | ecdhe_shared_secret | openssl_generic | 2 | 1 | 7 | 79835.1 [66013.9, 93656.4] | 21.01 | 19.53 | 26.56 | 34.79 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | liboqs_native | 2 | 1 | 7 | 41884.6 [40395.7, 43373.4] | 43.90 | 40.97 | 58.39 | 68.23 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | openssl_avx2 | 2 | 1 | 7 | 29334.4 [28430.2, 30238.6] | 63.63 | 59.63 | 86.26 | 98.30 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | openssl_generic | 2 | 1 | 7 | 28374.1 [27255.9, 29492.3] | 65.99 | 61.25 | 88.10 | 110.27 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | liboqs_native | 2 | 1 | 7 | 157469.7 [144221.9, 170717.6] | 8.01 | 7.22 | 12.31 | 18.78 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | openssl_avx2 | 2 | 1 | 7 | 87175.4 [82408.9, 91942.0] | 18.97 | 17.85 | 24.54 | 30.61 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | openssl_generic | 2 | 1 | 7 | 85223.0 [72777.0, 97668.9] | 20.23 | 17.98 | 29.78 | 45.52 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | liboqs_native | 2 | 1 | 7 | 221740.4 [182133.1, 261347.6] | 6.09 | 5.41 | 9.00 | 10.93 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | openssl_avx2 | 2 | 1 | 7 | 72713.0 [66283.1, 79142.9] | 23.48 | 21.82 | 31.00 | 37.56 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | openssl_generic | 2 | 1 | 7 | 72056.1 [61228.2, 82884.1] | 24.58 | 22.32 | 35.08 | 41.24 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | liboqs_native | 2 | 1 | 7 | 88164.4 [84212.5, 92116.3] | 18.67 | 17.60 | 22.61 | 29.73 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | openssl_avx2 | 2 | 1 | 7 | 29311.2 [28329.2, 30293.2] | 63.87 | 60.41 | 79.60 | 99.03 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | openssl_generic | 2 | 1 | 7 | 28133.8 [26661.0, 29606.6] | 66.60 | 61.42 | 93.04 | 113.21 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | liboqs_native | 2 | 1 | 7 | 190452.7 [173459.3, 207446.1] | 6.23 | 5.76 | 8.94 | 10.99 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | openssl_avx2 | 2 | 1 | 7 | 67968.4 [64726.3, 71210.4] | 25.85 | 24.52 | 32.91 | 41.58 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | openssl_generic | 2 | 1 | 7 | 65112.7 [62807.8, 67417.5] | 26.43 | 24.76 | 33.88 | 45.77 | 7 | 0 |
| X25519MLKEM768 | tls13_memory_bio_verified | openssl_avx2 | 2 | 1 | 7 | 4757.5 [4667.9, 4847.1] | 408.10 | 396.62 | 500.21 | 550.16 | 7 | 0 |
| X25519MLKEM768 | tls13_memory_bio_verified | openssl_generic | 2 | 1 | 7 | 4440.7 [4331.8, 4549.6] | 441.45 | 431.00 | 550.57 | 590.86 | 7 | 0 |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | openssl_avx2 | 2 | 8 | 7 | 100373.0 [86554.0, 114192.0] | 16.59 | 14.80 | 21.99 | 27.91 | 7 | 0 |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | openssl_generic | 2 | 8 | 7 | 93501.4 [82384.4, 104618.3] | 16.86 | 15.29 | 22.50 | 29.70 | 7 | 0 |
| X25519MLKEM768 | ecdhe_shared_secret | openssl_avx2 | 2 | 8 | 7 | 75577.2 [66583.9, 84570.4] | 21.44 | 18.93 | 29.97 | 45.85 | 7 | 0 |
| X25519MLKEM768 | ecdhe_shared_secret | openssl_generic | 2 | 8 | 7 | 77835.8 [74110.7, 81560.8] | 21.15 | 19.50 | 28.74 | 40.46 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | liboqs_native | 2 | 8 | 7 | 38479.9 [34270.1, 42689.7] | 46.14 | 41.69 | 65.24 | 78.71 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | openssl_avx2 | 2 | 8 | 7 | 29921.9 [28874.3, 30969.5] | 62.62 | 59.73 | 76.92 | 86.94 | 7 | 0 |
| X25519MLKEM768 | hybrid_server_complete | openssl_generic | 2 | 8 | 7 | 27513.8 [25047.1, 29980.6] | 67.63 | 62.75 | 93.64 | 125.52 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | liboqs_native | 2 | 8 | 7 | 156738.5 [125098.3, 188378.7] | 8.37 | 7.15 | 12.09 | 23.36 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | openssl_avx2 | 2 | 8 | 7 | 87552.0 [78734.1, 96369.9] | 19.22 | 17.85 | 24.66 | 36.33 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_decaps | openssl_generic | 2 | 8 | 7 | 89104.2 [80099.6, 98108.7] | 19.41 | 17.87 | 24.21 | 39.34 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | liboqs_native | 2 | 8 | 7 | 247973.9 [216923.3, 279024.4] | 5.83 | 5.26 | 9.03 | 10.84 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | openssl_avx2 | 2 | 8 | 7 | 66757.8 [60943.9, 72571.7] | 23.67 | 21.68 | 32.55 | 42.69 | 7 | 0 |
| X25519MLKEM768 | mlkem_client_keygen | openssl_generic | 2 | 8 | 7 | 74378.0 [71923.7, 76832.4] | 23.33 | 22.13 | 29.66 | 37.27 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | liboqs_native | 2 | 8 | 7 | 83051.5 [72921.1, 93181.8] | 19.30 | 17.55 | 25.08 | 36.14 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | openssl_avx2 | 2 | 8 | 7 | 28746.2 [26532.8, 30959.6] | 65.56 | 60.37 | 89.38 | 106.60 | 7 | 0 |
| X25519MLKEM768 | mlkem_complete_exchange | openssl_generic | 2 | 8 | 7 | 27511.0 [25368.8, 29653.3] | 66.14 | 61.22 | 90.17 | 104.14 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | liboqs_native | 2 | 8 | 7 | 198893.4 [165870.2, 231916.7] | 6.45 | 5.76 | 9.30 | 11.89 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | openssl_avx2 | 2 | 8 | 7 | 68748.3 [63383.8, 74112.7] | 25.83 | 24.51 | 33.07 | 41.46 | 7 | 0 |
| X25519MLKEM768 | mlkem_server_encaps | openssl_generic | 2 | 8 | 7 | 62315.2 [56404.6, 68225.7] | 28.03 | 24.99 | 42.38 | 61.41 | 7 | 0 |
| X25519MLKEM768 | tls13_memory_bio_verified | openssl_avx2 | 2 | 8 | 7 | 4854.3 [4666.8, 5041.7] | 399.93 | 382.37 | 502.41 | 545.89 | 7 | 0 |
| X25519MLKEM768 | tls13_memory_bio_verified | openssl_generic | 2 | 8 | 7 | 4571.0 [4521.1, 4620.9] | 426.00 | 414.15 | 510.37 | 549.43 | 7 | 0 |

## OpenSSL AVX2-capped throughput relative to generic dispatch

| Group | Scope | Workers | Batch | Paired speedup [95% CI] |
|---|---|---:|---:|---:|
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | 1 | 1 | 1.114× [1.051, 1.179] |
| SecP256r1MLKEM768 | ecdhe_shared_secret | 1 | 1 | 1.075× [1.032, 1.120] |
| SecP256r1MLKEM768 | hybrid_server_complete | 1 | 1 | 1.006× [0.922, 1.098] |
| SecP256r1MLKEM768 | mlkem_client_decaps | 1 | 1 | 1.027× [0.971, 1.087] |
| SecP256r1MLKEM768 | mlkem_client_keygen | 1 | 1 | 1.002× [0.948, 1.059] |
| SecP256r1MLKEM768 | mlkem_complete_exchange | 1 | 1 | 1.053× [0.990, 1.120] |
| SecP256r1MLKEM768 | mlkem_server_encaps | 1 | 1 | 1.104× [0.922, 1.322] |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | 1 | 1 | 1.060× [0.958, 1.173] |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | 1 | 8 | 1.071× [1.032, 1.111] |
| SecP256r1MLKEM768 | ecdhe_shared_secret | 1 | 8 | 1.042× [1.028, 1.056] |
| SecP256r1MLKEM768 | hybrid_server_complete | 1 | 8 | 1.086× [1.017, 1.160] |
| SecP256r1MLKEM768 | mlkem_client_decaps | 1 | 8 | 1.009× [0.948, 1.073] |
| SecP256r1MLKEM768 | mlkem_client_keygen | 1 | 8 | 1.032× [0.952, 1.118] |
| SecP256r1MLKEM768 | mlkem_complete_exchange | 1 | 8 | 0.971× [0.917, 1.028] |
| SecP256r1MLKEM768 | mlkem_server_encaps | 1 | 8 | 1.014× [0.861, 1.194] |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | 1 | 8 | 1.093× [0.928, 1.288] |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | 2 | 1 | 1.047× [0.905, 1.211] |
| SecP256r1MLKEM768 | ecdhe_shared_secret | 2 | 1 | 1.164× [1.054, 1.285] |
| SecP256r1MLKEM768 | hybrid_server_complete | 2 | 1 | 1.057× [0.993, 1.125] |
| SecP256r1MLKEM768 | mlkem_client_decaps | 2 | 1 | 1.010× [0.946, 1.079] |
| SecP256r1MLKEM768 | mlkem_client_keygen | 2 | 1 | 0.985× [0.913, 1.063] |
| SecP256r1MLKEM768 | mlkem_complete_exchange | 2 | 1 | 0.932× [0.784, 1.108] |
| SecP256r1MLKEM768 | mlkem_server_encaps | 2 | 1 | 1.074× [0.981, 1.177] |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | 2 | 1 | 1.096× [1.063, 1.129] |
| SecP256r1MLKEM768 | ecdhe_ephemeral_keygen | 2 | 8 | 0.984× [0.880, 1.100] |
| SecP256r1MLKEM768 | ecdhe_shared_secret | 2 | 8 | 1.041× [0.845, 1.283] |
| SecP256r1MLKEM768 | hybrid_server_complete | 2 | 8 | 1.102× [1.015, 1.197] |
| SecP256r1MLKEM768 | mlkem_client_decaps | 2 | 8 | 1.110× [0.998, 1.234] |
| SecP256r1MLKEM768 | mlkem_client_keygen | 2 | 8 | 1.087× [0.911, 1.296] |
| SecP256r1MLKEM768 | mlkem_complete_exchange | 2 | 8 | 1.007× [0.900, 1.126] |
| SecP256r1MLKEM768 | mlkem_server_encaps | 2 | 8 | 1.055× [0.958, 1.162] |
| SecP256r1MLKEM768 | tls13_memory_bio_verified | 2 | 8 | 1.054× [1.012, 1.098] |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | 1 | 1 | 1.011× [0.969, 1.055] |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | 1 | 1 | 1.016× [1.003, 1.029] |
| SecP384r1MLKEM1024 | hybrid_server_complete | 1 | 1 | 0.997× [0.986, 1.009] |
| SecP384r1MLKEM1024 | mlkem_client_decaps | 1 | 1 | 1.001× [0.925, 1.084] |
| SecP384r1MLKEM1024 | mlkem_client_keygen | 1 | 1 | 1.047× [1.000, 1.096] |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | 1 | 1 | 1.034× [0.962, 1.111] |
| SecP384r1MLKEM1024 | mlkem_server_encaps | 1 | 1 | 1.028× [0.966, 1.094] |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | 1 | 1 | 1.034× [1.009, 1.060] |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | 1 | 8 | 1.008× [0.976, 1.041] |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | 1 | 8 | 0.981× [0.961, 1.001] |
| SecP384r1MLKEM1024 | hybrid_server_complete | 1 | 8 | 1.013× [0.983, 1.044] |
| SecP384r1MLKEM1024 | mlkem_client_decaps | 1 | 8 | 0.988× [0.926, 1.054] |
| SecP384r1MLKEM1024 | mlkem_client_keygen | 1 | 8 | 1.021× [0.984, 1.059] |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | 1 | 8 | 0.982× [0.908, 1.062] |
| SecP384r1MLKEM1024 | mlkem_server_encaps | 1 | 8 | 1.013× [0.863, 1.191] |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | 1 | 8 | 1.057× [0.995, 1.123] |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | 2 | 1 | 0.986× [0.969, 1.004] |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | 2 | 1 | 1.017× [0.958, 1.080] |
| SecP384r1MLKEM1024 | hybrid_server_complete | 2 | 1 | 0.992× [0.930, 1.057] |
| SecP384r1MLKEM1024 | mlkem_client_decaps | 2 | 1 | 0.972× [0.788, 1.200] |
| SecP384r1MLKEM1024 | mlkem_client_keygen | 2 | 1 | 0.988× [0.881, 1.109] |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | 2 | 1 | 0.995× [0.927, 1.069] |
| SecP384r1MLKEM1024 | mlkem_server_encaps | 2 | 1 | 0.955× [0.828, 1.102] |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | 2 | 1 | 1.023× [1.006, 1.041] |
| SecP384r1MLKEM1024 | ecdhe_ephemeral_keygen | 2 | 8 | 0.980× [0.935, 1.028] |
| SecP384r1MLKEM1024 | ecdhe_shared_secret | 2 | 8 | 1.011× [0.966, 1.058] |
| SecP384r1MLKEM1024 | hybrid_server_complete | 2 | 8 | 0.984× [0.939, 1.031] |
| SecP384r1MLKEM1024 | mlkem_client_decaps | 2 | 8 | 1.238× [0.955, 1.603] |
| SecP384r1MLKEM1024 | mlkem_client_keygen | 2 | 8 | 1.018× [0.903, 1.147] |
| SecP384r1MLKEM1024 | mlkem_complete_exchange | 2 | 8 | 1.000× [0.822, 1.216] |
| SecP384r1MLKEM1024 | mlkem_server_encaps | 2 | 8 | 1.034× [0.906, 1.179] |
| SecP384r1MLKEM1024 | tls13_memory_bio_verified | 2 | 8 | 1.006× [0.976, 1.036] |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | 1 | 1 | 0.911× [0.795, 1.044] |
| X25519MLKEM768 | ecdhe_shared_secret | 1 | 1 | 0.980× [0.926, 1.036] |
| X25519MLKEM768 | hybrid_server_complete | 1 | 1 | 0.980× [0.893, 1.075] |
| X25519MLKEM768 | mlkem_client_decaps | 1 | 1 | 0.978× [0.850, 1.124] |
| X25519MLKEM768 | mlkem_client_keygen | 1 | 1 | 0.964× [0.832, 1.118] |
| X25519MLKEM768 | mlkem_complete_exchange | 1 | 1 | 0.974× [0.887, 1.068] |
| X25519MLKEM768 | mlkem_server_encaps | 1 | 1 | 0.949× [0.800, 1.126] |
| X25519MLKEM768 | tls13_memory_bio_verified | 1 | 1 | 1.090× [1.030, 1.153] |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | 1 | 8 | 1.027× [0.895, 1.179] |
| X25519MLKEM768 | ecdhe_shared_secret | 1 | 8 | 1.023× [0.971, 1.078] |
| X25519MLKEM768 | hybrid_server_complete | 1 | 8 | 1.062× [0.999, 1.128] |
| X25519MLKEM768 | mlkem_client_decaps | 1 | 8 | 1.022× [0.938, 1.112] |
| X25519MLKEM768 | mlkem_client_keygen | 1 | 8 | 1.011× [0.897, 1.138] |
| X25519MLKEM768 | mlkem_complete_exchange | 1 | 8 | 1.042× [0.962, 1.128] |
| X25519MLKEM768 | mlkem_server_encaps | 1 | 8 | 1.018× [0.950, 1.091] |
| X25519MLKEM768 | tls13_memory_bio_verified | 1 | 8 | 1.043× [0.977, 1.114] |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | 2 | 1 | 1.102× [0.998, 1.216] |
| X25519MLKEM768 | ecdhe_shared_secret | 2 | 1 | 1.038× [0.797, 1.352] |
| X25519MLKEM768 | hybrid_server_complete | 2 | 1 | 1.034× [0.979, 1.093] |
| X25519MLKEM768 | mlkem_client_decaps | 2 | 1 | 1.033× [0.851, 1.255] |
| X25519MLKEM768 | mlkem_client_keygen | 2 | 1 | 1.018× [0.897, 1.156] |
| X25519MLKEM768 | mlkem_complete_exchange | 2 | 1 | 1.043× [0.972, 1.118] |
| X25519MLKEM768 | mlkem_server_encaps | 2 | 1 | 1.043× [0.979, 1.112] |
| X25519MLKEM768 | tls13_memory_bio_verified | 2 | 1 | 1.071× [1.045, 1.098] |
| X25519MLKEM768 | ecdhe_ephemeral_keygen | 2 | 8 | 1.071× [0.834, 1.374] |
| X25519MLKEM768 | ecdhe_shared_secret | 2 | 8 | 0.965× [0.863, 1.078] |
| X25519MLKEM768 | hybrid_server_complete | 2 | 8 | 1.091× [0.972, 1.225] |
| X25519MLKEM768 | mlkem_client_decaps | 2 | 8 | 0.982× [0.871, 1.107] |
| X25519MLKEM768 | mlkem_client_keygen | 2 | 8 | 0.894× [0.819, 0.977] |
| X25519MLKEM768 | mlkem_complete_exchange | 2 | 8 | 1.045× [0.920, 1.187] |
| X25519MLKEM768 | mlkem_server_encaps | 2 | 8 | 1.105× [0.977, 1.251] |
| X25519MLKEM768 | tls13_memory_bio_verified | 2 | 8 | 1.061× [1.017, 1.107] |
