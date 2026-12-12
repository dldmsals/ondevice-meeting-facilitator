### A1-Whisper-A78

- measure 180s, warmup 0s, abort_reason=none, process exits=[('whisper', '0')]
- MemAvailable min 6314 MB (median 6495 MB), peak used 975 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 11.2% / p95 50.0% / max 51.0%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 87.6, 'gpu': 66.7, 'nsp(htp)': 58.9, 'ddr': 72.1, 'skin': 46.993}; CPU temp first-min 53.8 → last-min 54.0; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1809.638888888889, 'a78_cpu4-6': 1129.6222222222223, 'a78_cpu7': 1294.5}; HTP util not_available
- Process peak RSS (monitor): whisper=200MB (cpu avg 327%); sum of project RSS peak 199.5

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper base q5_1 | 6 | 0 | rtf | 0.2092 | 0.2092 | 0.2094 | 0.2094 | 0.2094 | processing_time_sec p50/p95=6.28/6.28; cpu_util_pct p50/p95=374/374; rate_achievement_pct=115.2; rtf_over_1=0 |

### A2-Whisper-A55

- measure 180s, warmup 0s, abort_reason=none, process exits=[('whisper', '0')]
- MemAvailable min 6281 MB (median 6377 MB), peak used 1008 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 37.1% / p95 50.9% / max 56.5%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 56.4, 'gpu': 47.3, 'nsp(htp)': 46.5, 'ddr': 50.8, 'skin': 42.2}; CPU temp first-min 50.1 → last-min 50.8; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1943.0666666666666, 'a78_cpu4-6': 751.4388888888889, 'a78_cpu7': 1083.3666666666666}; HTP util not_available
- Process peak RSS (monitor): whisper=199MB (cpu avg 378%); sum of project RSS peak 199.4

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper base q5_1 | 6 | 0 | rtf | 0.7627 | 0.7626 | 0.7634 | 0.7636 | 0.7636 | processing_time_sec p50/p95=22.9/22.9; cpu_util_pct p50/p95=375/375; rate_achievement_pct=104.1; rtf_over_1=0 |

### E0-Idle

- measure 300s, warmup 0s, abort_reason=none, process exits=[]
- MemAvailable min 6583 MB (median 6633 MB), peak used 706 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 1.2% / p95 1.4% / max 17.2%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 48.7, 'gpu': 45.3, 'nsp(htp)': 45.3, 'ddr': 46.9, 'skin': 44.665}; CPU temp first-min 43.9 → last-min 39.7; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1890.2983333333334, 'a78_cpu4-6': 713.51, 'a78_cpu7': 867.6533333333333}; HTP util not_available
- Process peak RSS (monitor): ; sum of project RSS peak None

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|

### E1-FaceDetection

- measure 300s, warmup 0s, abort_reason=none, process exits=[('fd', '0')]
- MemAvailable min 6218 MB (median 6286 MB), peak used 1071 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 16.5% / p95 18.3% / max 24.3%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 51.8, 'gpu': 44.2, 'nsp(htp)': 43.8, 'ddr': 46.9, 'skin': 41.702}; CPU temp first-min 46.4 → last-min 44.9; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1835.145, 'a78_cpu4-6': 764.49, 'a78_cpu7': 903.7966666666666}; HTP util not_available
- Process peak RSS (monitor): fd=180MB (cpu avg 19%); sum of project RSS peak 362.0

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Face Detection | 600 | 0 | inference_ms | 1.943 | 1.763 | 2.72 | 5.255 | 7.903 | queue_wait_ms p50/p95=0.383/3.38; preprocessing_ms p50/p95=29.8/36.5; rate_achievement_pct=100.2; on_time_pct=100 |

### E1-FaceLandmark

- measure 300s, warmup 0s, abort_reason=none, process exits=[('fl', '0')]
- MemAvailable min 6446 MB (median 6488 MB), peak used 843 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 5.8% / p95 6.0% / max 15.8%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 48.7, 'gpu': 39.5, 'nsp(htp)': 39.5, 'ddr': 41.1, 'skin': 37.387}; CPU temp first-min 39.8 → last-min 39.6; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1850.9758333333334, 'a78_cpu4-6': 744.9833333333333, 'a78_cpu7': 841.4166666666666}; HTP util not_available
- Process peak RSS (monitor): fl=167MB (cpu avg 36%); sum of project RSS peak 166.6

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Face Landmark | 9000 | 0 | inference_ms | 1.686 | 1.722 | 2.036 | 2.165 | 3.258 | queue_wait_ms p50/p95=0.535/1.4; preprocessing_ms p50/p95=11.7/16.3; rate_achievement_pct=100; on_time_pct=100 |

### E1-KoELECTRA

- measure 300s, warmup 0s, abort_reason=none, process exits=[('ke', '0')]
- MemAvailable min 6366 MB (median 6411 MB), peak used 923 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 1.2% / p95 1.4% / max 12.9%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 42.8, 'gpu': 38.4, 'nsp(htp)': 38.0, 'ddr': 40.3, 'skin': 36.428}; CPU temp first-min 38.0 → last-min 37.5; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1907.2191666666668, 'a78_cpu4-6': 735.0288888888889, 'a78_cpu7': 949.13}; HTP util not_available
- Process peak RSS (monitor): ke=236MB (cpu avg 1%); sum of project RSS peak 236.2

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| KoELECTRA-small int8 | 60 | 0 | inference_ms | 7.758 | 7.912 | 7.998 | 8.054 | 8.067 | queue_wait_ms p50/p95=0.464/0.501; preprocessing_ms p50/p95=4.54/4.93; rate_achievement_pct=101.7; on_time_pct=100; backlog_max=0; backlog_last=0 |

### E1-MeloTTS

- measure 300s, warmup 0s, abort_reason=none, process exits=[('melo', '0')]
- MemAvailable min 4525 MB (median 4673 MB), peak used 2764 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 15.3% / p95 58.4% / max 63.1%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 87.2, 'gpu': 58.1, 'nsp(htp)': 53.5, 'ddr': 64.3, 'skin': 44.933}; CPU temp first-min 47.1 → last-min 51.7; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1777.1433333333334, 'a78_cpu4-6': 1273.8222222222223, 'a78_cpu7': 1362.3366666666666}; HTP util not_available
- Process peak RSS (monitor): melo=2183MB (cpu avg 109%); sum of project RSS peak 2183.2

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| MeloTTS Korean | 10 | 0 | rtf | 2.12 | 2.141 | 2.213 | 2.214 | 2.214 | first_audio_sec p50/p95=7.84/8.93; processing_time_sec p50/p95=7.84/8.93; rate_achievement_pct=107.7; rtf_over_1=10 |

### E1-ODAS

- measure 300s, warmup 0s, abort_reason=none, process exits=[('odas', '0')]
- MemAvailable min 6563 MB (median 6597 MB), peak used 727 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 9.0% / p95 10.3% / max 17.8%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 47.5, 'gpu': 40.3, 'nsp(htp)': 39.9, 'ddr': 43.4, 'skin': 37.984}; CPU temp first-min 40.4 → last-min 39.5; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1748.4608333333333, 'a78_cpu4-6': 771.5333333333333, 'a78_cpu7': 866.6466666666666}; HTP util not_available
- Process peak RSS (monitor): odas=16MB (cpu avg 53%); sum of project RSS peak 15.9

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| ODAS 4ch (SSL/SST/SSS) | 296 | 0 | odas_cpu_pct | 52.98 | 53 | 60.8 | 64.7 | 65.9 | lag_ms p50/p95=-19.5/-19.2; audio_sec_per_sec p50/p95=1/1; max_lag_ms=-18.4; odas_died=False |

### E1-Qwen

- measure 300s, warmup 0s, abort_reason=none, process exits=[('qwen', '0')]
- MemAvailable min 4683 MB (median 4836 MB), peak used 2606 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 4.1% / p95 8.9% / max 19.8%, seconds >=95%: 0; GPU busy {'avg': 96.64, 'max': 100.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 69.7, 'gpu': 79.5, 'nsp(htp)': 58.5, 'ddr': 65.9, 'skin': 52.293}; CPU temp first-min 54.6 → last-min 63.2; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1686.315, 'a78_cpu4-6': 955.76, 'a78_cpu7': 1429.3066666666666}; HTP util not_available
- Process peak RSS (monitor): qwen=424MB (cpu avg 15%); sum of project RSS peak 424.4

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 29 | 0 | ttft_ms | 6551 | 6552 | 6567 | 6579 | 6583 | total_latency_ms p50/p95=1.05e+04/1.05e+04; tokens_per_sec p50/p95=6.59/6.62; rate_achievement_pct=48.33; mean_interval_s=10.5 |

### E1-TTS

- measure 300s, warmup 0s, abort_reason=none, process exits=[('tts', '0')]
- MemAvailable min 6365 MB (median 6438 MB), peak used 924 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 1.6% / p95 6.8% / max 15.6%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 53.7, 'gpu': 39.9, 'nsp(htp)': 38.7, 'ddr': 41.8, 'skin': 36.1}; CPU temp first-min 37.9 → last-min 38.0; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1847.3875, 'a78_cpu4-6': 777.0166666666667, 'a78_cpu7': 915.7266666666667}; HTP util not_available
- Process peak RSS (monitor): tts=264MB (cpu avg 4%); sum of project RSS peak 263.8

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| TTS (VITS ko) | 10 | 0 | rtf | 0.2008 | 0.1966 | 0.2269 | 0.2283 | 0.2286 | first_audio_sec p50/p95=0.512/0.643; processing_time_sec p50/p95=0.512/0.643; rate_achievement_pct=110.8; rtf_over_1=0 |

### E1-Whisper

- measure 300s, warmup 0s, abort_reason=none, process exits=[('whisper', '0')]
- MemAvailable min 6426 MB (median 6602 MB), peak used 863 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 12.5% / p95 48.9% / max 51.1%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 81.4, 'gpu': 62.0, 'nsp(htp)': 56.2, 'ddr': 67.1, 'skin': 46.348}; CPU temp first-min 53.3 → last-min 53.0; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1880.7725, 'a78_cpu4-6': 1126.6633333333334, 'a78_cpu7': 1328.9433333333334}; HTP util not_available
- Process peak RSS (monitor): whisper=199MB (cpu avg 319%); sum of project RSS peak 199.3

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper base q5_1 | 10 | 0 | rtf | 0.2466 | 0.2467 | 0.2476 | 0.2478 | 0.2479 | processing_time_sec p50/p95=7.4/7.43; cpu_util_pct p50/p95=358/359; rate_achievement_pct=108.2; rtf_over_1=0 |

### E1-WhisperSmall

- measure 300s, warmup 0s, abort_reason=none, process exits=[('whisper_small', '0')]
- MemAvailable min 6112 MB (median 6289 MB), peak used 1177 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 35.7% / p95 51.4% / max 58.7%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 96.2, 'gpu': 74.8, 'nsp(htp)': 67.4, 'ddr': 80.2, 'skin': 56.052}; CPU temp first-min 76.2 → last-min 83.7; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1864.8875, 'a78_cpu4-6': 1962.8866666666668, 'a78_cpu7': 2154.7533333333336}; HTP util not_available
- Process peak RSS (monitor): whisper_small=465MB (cpu avg 376%); sum of project RSS peak 464.9

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper small q5_1 | 10 | 0 | rtf | 0.7235 | 0.7258 | 0.7477 | 0.7487 | 0.7489 | processing_time_sec p50/p95=21.8/22.4; cpu_util_pct p50/p95=374/375; rate_achievement_pct=102.6; rtf_over_1=0 |

### E2-Core

- measure 600s, warmup 120s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0'), ('fd', '0'), ('fl', '0')]
- MemAvailable min 4092 MB (median 4297 MB), peak used 3197 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 39.3% / p95 72.5% / max 75.9%, seconds >=95%: 0; GPU busy {'avg': 97.65, 'max': 99.0}; GPU clk {'avg': 805.28, 'max': 812.0, 'min': 700.0}; GPU thermal_pwrlevel max 1.0
- Max temp °C {'cpu': 97.4, 'gpu': 94.6, 'nsp(htp)': 76.8, 'ddr': 88.4, 'skin': 63.291}; CPU temp first-min 79.8 → last-min 84.1; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1852.3841666666667, 'a78_cpu4-6': 1611.2733333333333, 'a78_cpu7': 1953.5166666666667}; HTP util not_available
- Process peak RSS (monitor): qwen=425MB (cpu avg 12%), whisper=200MB (cpu avg 355%), fd=182MB (cpu avg 21%), fl=167MB (cpu avg 23%); sum of project RSS peak 1160.4

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 54 | 0 | ttft_ms | 6843 | 6721 | 7214 | 7287 | 7290 | total_latency_ms p50/p95=1.09e+04/1.14e+04; tokens_per_sec p50/p95=6.33/6.41; rate_achievement_pct=45; mean_interval_s=10.97 |
| Whisper base q5_1 | 20 | 0 | rtf | 0.3914 | 0.3932 | 0.4117 | 0.4124 | 0.4126 | processing_time_sec p50/p95=11.8/12.4; cpu_util_pct p50/p95=359/361; rate_achievement_pct=103; rtf_over_1=0 |
| Face Detection | 1200 | 0 | inference_ms | 2.458 | 2.147 | 4.684 | 6.462 | 11.15 | queue_wait_ms p50/p95=0.328/2.84; preprocessing_ms p50/p95=29/42.3; rate_achievement_pct=100.1; on_time_pct=100 |
| Face Landmark | 18000 | 0 | inference_ms | 1.888 | 1.524 | 4.119 | 6.016 | 12.22 | queue_wait_ms p50/p95=0.327/1.49; preprocessing_ms p50/p95=6.33/13.4; rate_achievement_pct=100; on_time_pct=100 |

### E3-HTP

- measure 600s, warmup 120s, abort_reason=none, process exits=[('fd', '0'), ('fl', '0'), ('ke', '0')]
- MemAvailable min 5826 MB (median 5879 MB), peak used 1463 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 17.5% / p95 20.0% / max 27.3%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 53.7, 'gpu': 45.3, 'nsp(htp)': 45.3, 'ddr': 49.6, 'skin': 43.069}; CPU temp first-min 47.8 → last-min 45.5; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1858.6033333333332, 'a78_cpu4-6': 850.4988888888889, 'a78_cpu7': 882.145}; HTP util not_available
- Process peak RSS (monitor): fd=180MB (cpu avg 17%), fl=167MB (cpu avg 21%), ke=236MB (cpu avg 0%); sum of project RSS peak 775.0

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Face Detection | 1200 | 0 | inference_ms | 2.193 | 1.857 | 4.455 | 6.7 | 9.327 | queue_wait_ms p50/p95=0.401/3.97; preprocessing_ms p50/p95=28/36.7; rate_achievement_pct=100.1; on_time_pct=100 |
| Face Landmark | 18001 | 0 | inference_ms | 1.378 | 1.261 | 1.953 | 4.354 | 10.42 | queue_wait_ms p50/p95=0.326/1.78; preprocessing_ms p50/p95=6.25/12.6; rate_achievement_pct=100; on_time_pct=100 |
| KoELECTRA-small int8 | 120 | 0 | inference_ms | 7.619 | 7.082 | 10.18 | 11.79 | 12.2 | queue_wait_ms p50/p95=0.331/3.1; preprocessing_ms p50/p95=2.49/6.48; rate_achievement_pct=100.8; on_time_pct=100; backlog_max=0; backlog_last=0 |

### E4-CPU

- measure 600s, warmup 120s, abort_reason=none, process exits=[('whisper', '0'), ('tts', '0')]
- MemAvailable min 6137 MB (median 6328 MB), peak used 1152 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 13.1% / p95 51.2% / max 64.1%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 82.2, 'gpu': 62.0, 'nsp(htp)': 56.2, 'ddr': 67.1, 'skin': 45.944}; CPU temp first-min 52.2 → last-min 53.2; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1848.7045833333334, 'a78_cpu4-6': 1196.5388888888888, 'a78_cpu7': 1339.0833333333333}; HTP util not_available
- Process peak RSS (monitor): whisper=200MB (cpu avg 337%), tts=266MB (cpu avg 4%); sum of project RSS peak 465.7

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper base q5_1 | 20 | 0 | rtf | 0.2496 | 0.2496 | 0.2516 | 0.2517 | 0.2517 | processing_time_sec p50/p95=7.49/7.55; cpu_util_pct p50/p95=359/360; rate_achievement_pct=103.9; rtf_over_1=0 |
| TTS (VITS ko) | 20 | 0 | rtf | 0.203 | 0.2077 | 0.2298 | 0.254 | 0.26 | first_audio_sec p50/p95=0.526/0.695; processing_time_sec p50/p95=0.526/0.695; rate_achievement_pct=105.2; rtf_over_1=0 |

### E4b-CPU-Melo-ODAS

- measure 600s, warmup 120s, abort_reason=none, process exits=[('whisper', '0'), ('melo', '0'), ('odas', '0')]
- MemAvailable min 4249 MB (median 4549 MB), peak used 3040 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 36.7% / p95 91.7% / max 94.5%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 96.2, 'gpu': 72.1, 'nsp(htp)': 65.9, 'ddr': 79.1, 'skin': 52.801}; CPU temp first-min 62.7 → last-min 65.6; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1801.1841666666667, 'a78_cpu4-6': 1447.4894444444444, 'a78_cpu7': 1633.89}; HTP util not_available
- Process peak RSS (monitor): whisper=200MB (cpu avg 298%), melo=2214MB (cpu avg 130%), odas=16MB (cpu avg 41%); sum of project RSS peak 2429.0

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper base q5_1 | 20 | 0 | rtf | 0.331 | 0.3305 | 0.3427 | 0.3469 | 0.3479 | processing_time_sec p50/p95=9.91/10.3; cpu_util_pct p50/p95=315/319; rate_achievement_pct=103.5; rtf_over_1=0 |
| MeloTTS Korean | 20 | 0 | rtf | 2.976 | 3.005 | 3.239 | 3.246 | 3.248 | first_audio_sec p50/p95=10.9/12.3; processing_time_sec p50/p95=10.9/12.3; rate_achievement_pct=103.4; rtf_over_1=20 |
| ODAS 4ch (SSL/SST/SSS) | 594 | 0 | odas_cpu_pct | 40.54 | 48 | 57.8 | 59.8 | 61.8 | lag_ms p50/p95=-19.5/-17.7; audio_sec_per_sec p50/p95=1/1; max_lag_ms=-11.6; odas_died=False |

### E5-FullRealistic

- measure 1800s, warmup 120s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0'), ('fd', '0'), ('fl', '0'), ('ke', '0'), ('tts', '0')]
- MemAvailable min 3639 MB (median 3873 MB), peak used 3651 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 42.2% / p95 76.0% / max 93.3%, seconds >=95%: 0; GPU busy {'avg': 97.59277777777778, 'max': 99.0}; GPU clk {'avg': 801.5466666666666, 'max': 812.0, 'min': 700.0}; GPU thermal_pwrlevel max 1.0
- Max temp °C {'cpu': 96.6, 'gpu': 95.0, 'nsp(htp)': 77.5, 'ddr': 88.4, 'skin': 64.156}; CPU temp first-min 81.4 → last-min 85.0; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1828.2180555555556, 'a78_cpu4-6': 1674.960185185185, 'a78_cpu7': 1966.8983333333333}; HTP util not_available
- Process peak RSS (monitor): qwen=424MB (cpu avg 13%), whisper=200MB (cpu avg 335%), fd=184MB (cpu avg 21%), fl=167MB (cpu avg 22%), ke=236MB (cpu avg 1%), tts=269MB (cpu avg 5%); sum of project RSS peak 1668.3

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 163 | 0 | ttft_ms | 6931 | 6855 | 7334 | 7357 | 7362 | total_latency_ms p50/p95=1.1e+04/1.15e+04; tokens_per_sec p50/p95=6.3/6.38; rate_achievement_pct=45.28; mean_interval_s=11.08; first10min p95=7303 last10min p95=7326 (+0.3%) |
| Whisper base q5_1 | 60 | 0 | rtf | 0.4285 | 0.4304 | 0.4434 | 0.4477 | 0.4511 | processing_time_sec p50/p95=12.9/13.3; cpu_util_pct p50/p95=358/361; rate_achievement_pct=101; rtf_over_1=0; first10min p95=0.4316 last10min p95=0.4457 (+3.3%) |
| Face Detection | 3600 | 0 | inference_ms | 2.631 | 2.214 | 5.228 | 7.203 | 18.99 | queue_wait_ms p50/p95=0.352/2.86; preprocessing_ms p50/p95=29.4/44.6; rate_achievement_pct=100; on_time_pct=100; first10min p95=5.049 last10min p95=5.303 (+5.0%) |
| Face Landmark | 54001 | 0 | inference_ms | 1.817 | 1.479 | 3.852 | 5.992 | 23.43 | queue_wait_ms p50/p95=0.329/1.86; preprocessing_ms p50/p95=6.07/12.9; rate_achievement_pct=100; on_time_pct=100; first10min p95=3.803 last10min p95=3.922 (+3.1%) |
| KoELECTRA-small int8 | 360 | 0 | inference_ms | 8.645 | 8.153 | 12.27 | 15.91 | 20.58 | queue_wait_ms p50/p95=0.428/3.54; preprocessing_ms p50/p95=2.53/6.85; rate_achievement_pct=100.3; on_time_pct=100; backlog_max=0; backlog_last=0; first10min p95=11.17 last10min p95=11.31 (+1.2%) |
| TTS (VITS ko) | 60 | 0 | rtf | 0.307 | 0.3093 | 0.3521 | 0.3701 | 0.3822 | first_audio_sec p50/p95=0.748/1.14; processing_time_sec p50/p95=0.748/1.14; rate_achievement_pct=101.7; rtf_over_1=0; first10min p95=0.3513 last10min p95=0.3497 (-0.5%) |

### E5b-FullRealistic-Melo-ODAS

- measure 1800s, warmup 120s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0'), ('fd', '0'), ('fl', '0'), ('ke', '0'), ('melo', '0'), ('odas', '0')]
- MemAvailable min 1631 MB (median 1977 MB), peak used 5658 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 76.6% / p95 95.6% / max 97.1%, seconds >=95%: 237; GPU busy {'avg': 96.83666666666667, 'max': 99.0}; GPU clk {'avg': 789.9733333333334, 'max': 812.0, 'min': 700.0}; GPU thermal_pwrlevel max 1.0
- Max temp °C {'cpu': 96.6, 'gpu': 95.0, 'nsp(htp)': 79.1, 'ddr': 89.2, 'skin': 66.432}; CPU temp first-min 90.7 → last-min 91.7; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1943.7140277777778, 'a78_cpu4-6': 2130.1814814814816, 'a78_cpu7': 2456.508333333333}; HTP util not_available
- Process peak RSS (monitor): qwen=315MB (cpu avg 13%), whisper=200MB (cpu avg 277%), fd=183MB (cpu avg 20%), fl=164MB (cpu avg 20%), ke=235MB (cpu avg 1%), melo=2050MB (cpu avg 206%), odas=16MB (cpu avg 31%); sum of project RSS peak 3321.5000000000005

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 153 | 0 | ttft_ms | 7358 | 7416 | 7717 | 7761 | 7818 | total_latency_ms p50/p95=1.18e+04/1.23e+04; tokens_per_sec p50/p95=5.91/6.35; rate_achievement_pct=42.5; mean_interval_s=11.75; first10min p95=7741 last10min p95=7717 (-0.3%) |
| Whisper base q5_1 | 60 | 0 | rtf | 0.7594 | 0.7571 | 0.8114 | 0.8313 | 0.8404 | processing_time_sec p50/p95=22.7/24.3; cpu_util_pct p50/p95=282/290; rate_achievement_pct=100.5; rtf_over_1=0; first10min p95=0.8017 last10min p95=0.8084 (+0.8%) |
| Face Detection | 3600 | 0 | inference_ms | 3.164 | 2.485 | 7.06 | 10.07 | 20.84 | queue_wait_ms p50/p95=0.317/3.28; preprocessing_ms p50/p95=26.8/54.2; rate_achievement_pct=100; on_time_pct=100; first10min p95=7.29 last10min p95=6.7 (-8.1%) |
| Face Landmark | 54001 | 0 | inference_ms | 2.635 | 1.815 | 6.871 | 10.71 | 41.66 | queue_wait_ms p50/p95=0.458/3.77; preprocessing_ms p50/p95=5.29/15.1; rate_achievement_pct=100; on_time_pct=99.95; first10min p95=6.96 last10min p95=6.759 (-2.9%) |
| KoELECTRA-small int8 | 360 | 0 | inference_ms | 10.29 | 9.432 | 15.83 | 20.15 | 23.85 | queue_wait_ms p50/p95=0.51/4.55; preprocessing_ms p50/p95=2.31/10; rate_achievement_pct=100.3; on_time_pct=100; backlog_max=0; backlog_last=0; first10min p95=16.17 last10min p95=15.17 (-6.2%) |
| MeloTTS Korean | 60 | 0 | rtf | 6.024 | 6.1 | 6.375 | 6.444 | 6.446 | first_audio_sec p50/p95=22.2/25.6; processing_time_sec p50/p95=22.2/25.6; rate_achievement_pct=100.6; rtf_over_1=60; first10min p95=6.291 last10min p95=6.442 (+2.4%) |
| ODAS 4ch (SSL/SST/SSS) | 1780 | 0 | odas_cpu_pct | 30.63 | 30 | 39.3 | 44 | 53 | lag_ms p50/p95=-19.3/-16; audio_sec_per_sec p50/p95=1/1; max_lag_ms=-3; odas_died=False; first10min p95=39.34 last10min p95=39 (-0.9%) |

### E7-Soak

- measure 3600s, warmup 120s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0'), ('fd', '0'), ('fl', '0'), ('ke', '0'), ('tts', '0')]
- MemAvailable min 3570 MB (median 3750 MB), peak used 3719 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 42.4% / p95 75.9% / max 91.9%, seconds >=95%: 0; GPU busy {'avg': 97.59694444444445, 'max': 99.0}; GPU clk {'avg': 801.2355555555556, 'max': 812.0, 'min': 700.0}; GPU thermal_pwrlevel max 1.0
- Max temp °C {'cpu': 96.6, 'gpu': 95.0, 'nsp(htp)': 77.5, 'ddr': 88.8, 'skin': 64.028}; CPU temp first-min 83.7 → last-min 85.0; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1844.1022222222223, 'a78_cpu4-6': 1684.048611111111, 'a78_cpu7': 1992.6030555555556}; HTP util not_available
- Process peak RSS (monitor): qwen=424MB (cpu avg 13%), whisper=200MB (cpu avg 337%), fd=184MB (cpu avg 21%), fl=167MB (cpu avg 22%), ke=238MB (cpu avg 1%), tts=269MB (cpu avg 6%); sum of project RSS peak 1675.0000000000002

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 326 | 0 | ttft_ms | 6949 | 6870 | 7340 | 7378 | 7386 | total_latency_ms p50/p95=1.1e+04/1.15e+04; tokens_per_sec p50/p95=6.34/6.43; rate_achievement_pct=45.28; mean_interval_s=11.07; first10min p95=7332 last10min p95=7348 (+0.2%) |
| Whisper base q5_1 | 120 | 0 | rtf | 0.4319 | 0.4329 | 0.4456 | 0.4477 | 0.4541 | processing_time_sec p50/p95=13/13.4; cpu_util_pct p50/p95=358/361; rate_achievement_pct=100.5; rtf_over_1=0; first10min p95=0.434 last10min p95=0.4441 (+2.3%) |
| Face Detection | 7200 | 0 | inference_ms | 2.547 | 2.161 | 4.957 | 7.101 | 12.68 | queue_wait_ms p50/p95=0.322/2.87; preprocessing_ms p50/p95=29/45.5; rate_achievement_pct=100; on_time_pct=100; first10min p95=5.012 last10min p95=5.135 (+2.5%) |
| Face Landmark | 108001 | 0 | inference_ms | 1.901 | 1.5 | 4.275 | 6.972 | 24.84 | queue_wait_ms p50/p95=0.323/1.71; preprocessing_ms p50/p95=6.06/12.1; rate_achievement_pct=100; on_time_pct=100; first10min p95=4.436 last10min p95=4.083 (-8.0%) |
| KoELECTRA-small int8 | 720 | 0 | inference_ms | 9.125 | 8.627 | 13.13 | 16.52 | 20.54 | queue_wait_ms p50/p95=0.432/2.57; preprocessing_ms p50/p95=2.57/7.01; rate_achievement_pct=100.1; on_time_pct=100; backlog_max=0; backlog_last=0; first10min p95=14.07 last10min p95=13.04 (-7.3%) |
| TTS (VITS ko) | 120 | 0 | rtf | 0.325 | 0.3191 | 0.4038 | 0.6394 | 0.6451 | first_audio_sec p50/p95=0.812/1.21; processing_time_sec p50/p95=0.812/1.21; rate_achievement_pct=100.8; rtf_over_1=0; first10min p95=0.3497 last10min p95=0.3687 (+5.5%) |

### E7b-Soak-Melo-ODAS

- measure 3600s, warmup 120s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0'), ('fd', '0'), ('fl', '0'), ('ke', '0'), ('melo', '0'), ('odas', '0')]
- MemAvailable min 1666 MB (median 1986 MB), peak used 5623 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 76.2% / p95 95.6% / max 97.5%, seconds >=95%: 431; GPU busy {'avg': 96.95777777777778, 'max': 99.0}; GPU clk {'avg': 790.8444444444444, 'max': 812.0, 'min': 700.0}; GPU thermal_pwrlevel max 1.0
- Max temp °C {'cpu': 96.6, 'gpu': 95.0, 'nsp(htp)': 79.1, 'ddr': 89.2, 'skin': 65.988}; CPU temp first-min 91.0 → last-min 91.6; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1937.216736111111, 'a78_cpu4-6': 2120.9968518518517, 'a78_cpu7': 2444.7122222222224}; HTP util not_available
- Process peak RSS (monitor): qwen=320MB (cpu avg 13%), whisper=200MB (cpu avg 269%), fd=135MB (cpu avg 20%), fl=117MB (cpu avg 20%), ke=174MB (cpu avg 1%), melo=2083MB (cpu avg 205%), odas=14MB (cpu avg 31%); sum of project RSS peak 3175.7000000000003

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 308 | 0 | ttft_ms | 7313 | 7389 | 7714 | 7764 | 7782 | total_latency_ms p50/p95=1.18e+04/1.22e+04; tokens_per_sec p50/p95=5.94/6.39; rate_achievement_pct=42.78; mean_interval_s=11.69; first10min p95=7715 last10min p95=7718 (+0.0%) |
| Whisper base q5_1 | 120 | 0 | rtf | 0.7514 | 0.7525 | 0.7999 | 0.8197 | 0.834 | processing_time_sec p50/p95=22.6/24; cpu_util_pct p50/p95=279/289; rate_achievement_pct=100.2; rtf_over_1=0; first10min p95=0.7706 last10min p95=0.8182 (+6.2%) |
| Face Detection | 7200 | 0 | inference_ms | 3.157 | 2.503 | 6.788 | 10.38 | 37.35 | queue_wait_ms p50/p95=0.33/3.58; preprocessing_ms p50/p95=26.4/53.2; rate_achievement_pct=100; on_time_pct=100; first10min p95=6.935 last10min p95=6.876 (-0.9%) |
| Face Landmark | 108001 | 0 | inference_ms | 2.622 | 1.825 | 6.743 | 10.42 | 39.42 | queue_wait_ms p50/p95=0.436/3.84; preprocessing_ms p50/p95=5.27/16.1; rate_achievement_pct=100; on_time_pct=99.93; first10min p95=6.452 last10min p95=6.903 (+7.0%) |
| KoELECTRA-small int8 | 720 | 0 | inference_ms | 9.935 | 9.35 | 14.97 | 17.2 | 22.39 | queue_wait_ms p50/p95=0.527/4.65; preprocessing_ms p50/p95=2.12/8.81; rate_achievement_pct=100.1; on_time_pct=100; backlog_max=0; backlog_last=0; first10min p95=14.53 last10min p95=14.67 (+1.0%) |
| MeloTTS Korean | 120 | 0 | rtf | 6.006 | 6.072 | 6.396 | 6.573 | 7.386 | first_audio_sec p50/p95=22.3/25.2; processing_time_sec p50/p95=22.3/25.2; rate_achievement_pct=100.3; rtf_over_1=120; first10min p95=6.374 last10min p95=6.416 (+0.7%) |
| ODAS 4ch (SSL/SST/SSS) | 3559 | 0 | odas_cpu_pct | 30.92 | 30.4 | 40 | 44 | 52 | lag_ms p50/p95=-19.1/-15.9; audio_sec_per_sec p50/p95=1/1; max_lag_ms=-6.7; odas_died=False; first10min p95=40.2 last10min p95=39.66 (-1.3%) |

### E8-FullRealistic-WhisperA78

- measure 600s, warmup 120s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0'), ('fd', '0'), ('fl', '0'), ('ke', '0'), ('tts', '0')]
- MemAvailable min 3618 MB (median 3827 MB), peak used 3671 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 41.4% / p95 75.1% / max 89.2%, seconds >=95%: 0; GPU busy {'avg': 97.58166666666666, 'max': 99.0}; GPU clk {'avg': 805.4666666666667, 'max': 812.0, 'min': 700.0}; GPU thermal_pwrlevel max 1.0
- Max temp °C {'cpu': 96.2, 'gpu': 94.6, 'nsp(htp)': 76.8, 'ddr': 88.4, 'skin': 63.47}; CPU temp first-min 81.4 → last-min 84.2; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1815.2620833333333, 'a78_cpu4-6': 1677.588888888889, 'a78_cpu7': 1987.605}; HTP util not_available
- Process peak RSS (monitor): qwen=424MB (cpu avg 14%), whisper=200MB (cpu avg 354%), fd=179MB (cpu avg 22%), fl=167MB (cpu avg 23%), ke=236MB (cpu avg 1%), tts=269MB (cpu avg 7%); sum of project RSS peak 1664.8999999999999

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 55 | 0 | ttft_ms | 6905 | 6822 | 7284 | 7346 | 7366 | total_latency_ms p50/p95=1.1e+04/1.14e+04; tokens_per_sec p50/p95=6.35/6.39; rate_achievement_pct=45.83; mean_interval_s=11.04 |
| Whisper base q5_1 | 20 | 0 | rtf | 0.4037 | 0.4041 | 0.4314 | 0.4348 | 0.4357 | processing_time_sec p50/p95=12.1/12.9; cpu_util_pct p50/p95=351/356; rate_achievement_pct=103; rtf_over_1=0 |
| Face Detection | 1200 | 0 | inference_ms | 2.586 | 2.246 | 4.962 | 6.901 | 9.498 | queue_wait_ms p50/p95=0.352/3.23; preprocessing_ms p50/p95=29.5/46.2; rate_achievement_pct=100.1; on_time_pct=100 |
| Face Landmark | 18001 | 0 | inference_ms | 1.902 | 1.505 | 4.266 | 6.977 | 14.66 | queue_wait_ms p50/p95=0.334/1.86; preprocessing_ms p50/p95=6.19/12.5; rate_achievement_pct=100; on_time_pct=100 |
| KoELECTRA-small int8 | 120 | 0 | inference_ms | 9.244 | 8.921 | 13.2 | 15.43 | 17.05 | queue_wait_ms p50/p95=0.431/3.9; preprocessing_ms p50/p95=2.6/7.79; rate_achievement_pct=100.8; on_time_pct=100; backlog_max=0; backlog_last=0 |
| TTS (VITS ko) | 20 | 0 | rtf | 0.3888 | 0.381 | 0.5486 | 0.5972 | 0.6093 | first_audio_sec p50/p95=0.894/1.57; processing_time_sec p50/p95=0.894/1.57; rate_achievement_pct=105.1; rtf_over_1=0 |

### P1-Qwen+Whisper

- measure 300s, warmup 120s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0')]
- MemAvailable min 4420 MB (median 4520 MB), peak used 2870 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 27.7% / p95 52.7% / max 55.5%, seconds >=95%: 0; GPU busy {'avg': 97.72333333333333, 'max': 99.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 91.9, 'gpu': 93.4, 'nsp(htp)': 72.9, 'ddr': 84.1, 'skin': 60.735}; CPU temp first-min 78.4 → last-min 80.4; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1793.9525, 'a78_cpu4-6': 903.1011111111111, 'a78_cpu7': 2194.22}; HTP util not_available
- Process peak RSS (monitor): qwen=424MB (cpu avg 11%), whisper=200MB (cpu avg 352%); sum of project RSS peak 623.7

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 28 | 0 | ttft_ms | 6593 | 6570 | 6681 | 6697 | 6703 | total_latency_ms p50/p95=1.06e+04/1.07e+04; tokens_per_sec p50/p95=6.54/6.62; rate_achievement_pct=46.67; mean_interval_s=10.57 |
| Whisper base q5_1 | 10 | 0 | rtf | 0.5132 | 0.5126 | 0.5216 | 0.5221 | 0.5222 | processing_time_sec p50/p95=15.4/15.6; cpu_util_pct p50/p95=371/372; rate_achievement_pct=105.1; rtf_over_1=0 |

### P2-Qwen+Vision

- measure 300s, warmup 120s, abort_reason=none, process exits=[('qwen', '0'), ('fd', '0'), ('fl', '0')]
- MemAvailable min 4159 MB (median 4195 MB), peak used 3130 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 20.9% / p95 24.9% / max 36.4%, seconds >=95%: 0; GPU busy {'avg': 97.45, 'max': 99.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 80.2, 'gpu': 85.7, 'nsp(htp)': 66.7, 'ddr': 74.8, 'skin': 57.955}; CPU temp first-min 69.8 → last-min 72.2; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1816.3866666666668, 'a78_cpu4-6': 794.4666666666667, 'a78_cpu7': 1680.7733333333333}; HTP util not_available
- Process peak RSS (monitor): qwen=425MB (cpu avg 12%), fd=181MB (cpu avg 20%), fl=167MB (cpu avg 22%); sum of project RSS peak 959.6

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 28 | 0 | ttft_ms | 6678 | 6678 | 6699 | 6707 | 6710 | total_latency_ms p50/p95=1.07e+04/1.08e+04; tokens_per_sec p50/p95=6.42/6.44; rate_achievement_pct=46.67; mean_interval_s=10.73 |
| Face Detection | 600 | 0 | inference_ms | 2.425 | 2.054 | 4.857 | 7.05 | 10 | queue_wait_ms p50/p95=0.311/3.23; preprocessing_ms p50/p95=30.2/47.2; rate_achievement_pct=100.2; on_time_pct=100 |
| Face Landmark | 9000 | 0 | inference_ms | 1.767 | 1.446 | 3.901 | 6.049 | 13.19 | queue_wait_ms p50/p95=0.324/1.39; preprocessing_ms p50/p95=6.83/14.3; rate_achievement_pct=100; on_time_pct=100 |

### P3-Whisper+Vision

- measure 300s, warmup 120s, abort_reason=none, process exits=[('whisper', '0'), ('fd', '0'), ('fl', '0')]
- MemAvailable min 5766 MB (median 5958 MB), peak used 1524 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 34.9% / p95 56.4% / max 63.4%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 72.0, 'gpu': 59.7, 'nsp(htp)': 57.4, 'ddr': 65.5, 'skin': 49.482}; CPU temp first-min 60.3 → last-min 60.3; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1884.4, 'a78_cpu4-6': 765.6488888888889, 'a78_cpu7': 1698.18}; HTP util not_available
- Process peak RSS (monitor): whisper=199MB (cpu avg 351%), fd=181MB (cpu avg 13%), fl=167MB (cpu avg 15%); sum of project RSS peak 733.6999999999999

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper base q5_1 | 10 | 0 | rtf | 0.4609 | 0.4613 | 0.4668 | 0.4674 | 0.4676 | processing_time_sec p50/p95=13.8/14; cpu_util_pct p50/p95=373/374; rate_achievement_pct=105.7; rtf_over_1=0 |
| Face Detection | 600 | 0 | inference_ms | 1.834 | 1.7 | 2.534 | 4.823 | 5.954 | queue_wait_ms p50/p95=0.298/3.31; preprocessing_ms p50/p95=21.7/35.1; rate_achievement_pct=100.2; on_time_pct=100 |
| Face Landmark | 9001 | 0 | inference_ms | 1.239 | 1.178 | 1.727 | 3.27 | 9.437 | queue_wait_ms p50/p95=0.291/1.04; preprocessing_ms p50/p95=2.69/10.8; rate_achievement_pct=100; on_time_pct=100 |

### P4-Landmark+KoELECTRA

- measure 300s, warmup 120s, abort_reason=none, process exits=[('fl', '0'), ('ke', '0')]
- MemAvailable min 6110 MB (median 6134 MB), peak used 1179 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 6.0% / p95 6.2% / max 16.8%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 49.0, 'gpu': 41.5, 'nsp(htp)': 41.1, 'ddr': 44.9, 'skin': 39.316}; CPU temp first-min 41.3 → last-min 40.1; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1669.7866666666666, 'a78_cpu4-6': 700.9966666666667, 'a78_cpu7': 947.4533333333334}; HTP util not_available
- Process peak RSS (monitor): fl=167MB (cpu avg 37%), ke=237MB (cpu avg 1%); sum of project RSS peak 403.8

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Face Landmark | 9000 | 0 | inference_ms | 1.707 | 1.685 | 2.631 | 2.826 | 4.756 | queue_wait_ms p50/p95=0.504/1.4; preprocessing_ms p50/p95=11.8/16.4; rate_achievement_pct=100; on_time_pct=100 |
| KoELECTRA-small int8 | 60 | 0 | inference_ms | 7.489 | 7.091 | 9.76 | 9.833 | 9.904 | queue_wait_ms p50/p95=0.47/2.66; preprocessing_ms p50/p95=6.55/7.78; rate_achievement_pct=101.7; on_time_pct=100; backlog_max=0; backlog_last=0 |

### P5-Whisper+TTS

- measure 300s, warmup 120s, abort_reason=none, process exits=[('whisper', '0'), ('tts', '0')]
- MemAvailable min 6021 MB (median 6228 MB), peak used 1268 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 24.0% / p95 63.2% / max 81.6%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 70.1, 'gpu': 52.3, 'nsp(htp)': 50.4, 'ddr': 57.7, 'skin': 43.938}; CPU temp first-min 51.1 → last-min 51.9; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1923.955, 'a78_cpu4-6': 783.1177777777777, 'a78_cpu7': 1650.1066666666666}; HTP util not_available
- Process peak RSS (monitor): whisper=199MB (cpu avg 361%), tts=264MB (cpu avg 12%); sum of project RSS peak 463.5

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper base q5_1 | 10 | 0 | rtf | 0.4563 | 0.4563 | 0.4606 | 0.4606 | 0.4606 | processing_time_sec p50/p95=13.7/13.8; cpu_util_pct p50/p95=373/375; rate_achievement_pct=105.8; rtf_over_1=0 |
| TTS (VITS ko) | 10 | 0 | rtf | 0.6644 | 0.6665 | 0.7672 | 0.7832 | 0.7872 | first_audio_sec p50/p95=1.68/2.16; processing_time_sec p50/p95=1.68/2.16; rate_achievement_pct=110.6; rtf_over_1=0 |

### P6-Whisper+ODAS

- measure 300s, warmup 120s, abort_reason=none, process exits=[('whisper', '0'), ('odas', '0')]
- MemAvailable min 6393 MB (median 6567 MB), peak used 896 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 19.9% / p95 55.0% / max 58.2%, seconds >=95%: 0; GPU busy {'avg': 0.0, 'max': 0.0}; GPU clk {'avg': 812.0, 'max': 812.0, 'min': 812.0}; GPU thermal_pwrlevel max 0
- Max temp °C {'cpu': 84.1, 'gpu': 61.2, 'nsp(htp)': 55.4, 'ddr': 66.7, 'skin': 44.975}; CPU temp first-min 51.9 → last-min 53.0; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1811.92, 'a78_cpu4-6': 1163.798888888889, 'a78_cpu7': 1391.6166666666666}; HTP util not_available
- Process peak RSS (monitor): whisper=199MB (cpu avg 321%), odas=16MB (cpu avg 49%); sum of project RSS peak 215.0

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Whisper base q5_1 | 10 | 0 | rtf | 0.2438 | 0.2439 | 0.2447 | 0.2449 | 0.2449 | processing_time_sec p50/p95=7.32/7.34; cpu_util_pct p50/p95=357/358; rate_achievement_pct=108.2; rtf_over_1=0 |
| ODAS 4ch (SSL/SST/SSS) | 297 | 0 | odas_cpu_pct | 48.97 | 51 | 57.92 | 60.04 | 62 | lag_ms p50/p95=-19.4/-19.2; audio_sec_per_sec p50/p95=1/1; max_lag_ms=-18.3; odas_died=False |

### E6-Stress

- measure 600s, warmup 0s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0'), ('fd', '0'), ('fl', '0'), ('tts', '0'), ('ke', '0')]
- MemAvailable min 3606 MB (median 3667 MB), peak used 3683 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 97.1% / p95 99.2% / max 99.7%, seconds >=95%: 582; GPU busy {'avg': 96.54333333333334, 'max': 99.0}; GPU clk {'avg': 786.3066666666666, 'max': 812.0, 'min': 608.0}; GPU thermal_pwrlevel max 2.0
- Max temp °C {'cpu': 97.0, 'gpu': 95.0, 'nsp(htp)': 85.3, 'ddr': 91.1, 'skin': 67.562}; CPU temp first-min 93.8 → last-min 94.8; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1958.0, 'a78_cpu4-6': 2400.0, 'a78_cpu7': 2705.1116666666667}; HTP util not_available
- Process peak RSS (monitor): qwen=426MB (cpu avg 13%), whisper=200MB (cpu avg 256%), fd=183MB (cpu avg 88%), fl=166MB (cpu avg 52%), ke=238MB (cpu avg 37%), tts=340MB (cpu avg 192%); sum of project RSS peak 1735.0

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 43 | 0 | ttft_ms | 9003 | 8248 | 1.388e+04 | 1.39e+04 | 1.391e+04 | total_latency_ms p50/p95=1.31e+04/1.94e+04; tokens_per_sec p50/p95=5.21/5.39; mean_interval_s=14.21 |
| Whisper base q5_1 | 16 | 0 | rtf | 1.25 | 1.266 | 1.312 | 1.316 | 1.317 | processing_time_sec p50/p95=38/39.4; cpu_util_pct p50/p95=259/266; rtf_over_1=16 |
| Face Detection | 18084 | 0 | inference_ms | 4.675 | 4.18 | 9.5 | 12.13 | 25.24 | queue_wait_ms p50/p95=0/0; preprocessing_ms p50/p95=18.5/43.4 |
| Face Landmark | 50629 | 0 | inference_ms | 4.629 | 4.247 | 9.618 | 12.49 | 42.77 | queue_wait_ms p50/p95=0/0; preprocessing_ms p50/p95=5.08/15.6 |
| KoELECTRA-small int8 | 45593 | 0 | inference_ms | 8.279 | 7.763 | 12.44 | 15.57 | 37.32 | queue_wait_ms p50/p95=8.87/16.2; preprocessing_ms p50/p95=2.14/9.57; backlog_max=1; backlog_last=1 |
| TTS (VITS ko) | 447 | 0 | rtf | 0.5181 | 0.5164 | 0.681 | 0.7493 | 0.8423 | first_audio_sec p50/p95=1.3/1.95; processing_time_sec p50/p95=1.3/1.95; rtf_over_1=0 |

### E6b-Stress-All

- measure 600s, warmup 0s, abort_reason=none, process exits=[('qwen', '0'), ('whisper', '0'), ('fd', '0'), ('fl', '0'), ('melo', '0'), ('odas', '0'), ('ke', '0')]
- MemAvailable min 1800 MB (median 2037 MB), peak used 5489 MB of 7289 MB, swap max 0 MB, OOM events 0
- CPU total avg 96.9% / p95 98.9% / max 99.7%, seconds >=95%: 590; GPU busy {'avg': 93.97666666666667, 'max': 99.0}; GPU clk {'avg': 781.7066666666667, 'max': 812.0, 'min': 608.0}; GPU thermal_pwrlevel max 2.0
- Max temp °C {'cpu': 96.2, 'gpu': 95.4, 'nsp(htp)': 85.7, 'ddr': 90.7, 'skin': 68.247}; CPU temp first-min 93.7 → last-min 94.7; CPU freq caps {'policy0': {'min_max_mhz': 1958.0, 'hw_max_mhz': 1958, 'capped': False}, 'policy4': {'min_max_mhz': 2400.0, 'hw_max_mhz': 2400, 'capped': False}, 'policy7': {'min_max_mhz': 2707.0, 'hw_max_mhz': 2707, 'capped': False}}; CPU avg running MHz {'a55_cpu0-3': 1958.0, 'a78_cpu4-6': 2400.0, 'a78_cpu7': 2706.68}; HTP util not_available
- Process peak RSS (monitor): qwen=375MB (cpu avg 11%), whisper=199MB (cpu avg 123%), fd=170MB (cpu avg 65%), fl=155MB (cpu avg 40%), ke=225MB (cpu avg 30%), melo=2013MB (cpu avg 125%), odas=16MB (cpu avg 258%); sum of project RSS peak 3239.8999999999996

| model | n | errors | metric | avg | p50 | p95 | p99 | max | extra |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_0 | 42 | 0 | ttft_ms | 8979 | 8080 | 1.362e+04 | 1.368e+04 | 1.372e+04 | total_latency_ms p50/p95=1.34e+04/1.96e+04; tokens_per_sec p50/p95=4.8/5.33; mean_interval_s=14.54 |
| Whisper base q5_1 | 7 | 0 | rtf | 2.902 | 3.384 | 3.673 | 3.766 | 3.789 | processing_time_sec p50/p95=102/110; cpu_util_pct p50/p95=121/170; rtf_over_1=7 |
| Face Detection | 14661 | 0 | inference_ms | 4.819 | 4.091 | 10.61 | 15.24 | 37.88 | queue_wait_ms p50/p95=0/0; preprocessing_ms p50/p95=20.1/67.4 |
| Face Landmark | 42478 | 0 | inference_ms | 4.948 | 4.268 | 11.38 | 16.55 | 40.89 | queue_wait_ms p50/p95=0/0; preprocessing_ms p50/p95=5.82/22.6 |
| KoELECTRA-small int8 | 40985 | 0 | inference_ms | 8.814 | 7.879 | 14.91 | 19.91 | 43.53 | queue_wait_ms p50/p95=9.36/19.9; preprocessing_ms p50/p95=2.22/13.4; backlog_max=1; backlog_last=1 |
| MeloTTS Korean | 11 | 0 | rtf | 14.7 | 15.18 | 16.37 | 16.54 | 16.58 | first_audio_sec p50/p95=58/67; processing_time_sec p50/p95=58/67; rtf_over_1=11 |
| ODAS 4ch (SSL/SST/SSS) | 597 | 0 | odas_cpu_pct | 258 | 260.8 | 316.5 | 335.8 | 352.9 | lag_ms p50/p95=-6.19e+06/-6.03e+05; audio_sec_per_sec p50/p95=21.1/30.4; max_lag_ms=-3.728e+04; odas_died=False |
