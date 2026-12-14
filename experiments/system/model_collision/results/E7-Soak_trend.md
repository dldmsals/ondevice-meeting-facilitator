# E7-Soak trend (10-minute windows of the measurement phase)

| window | MemAvailable avg MB | MemAvailable min MB | project RSS sum avg MB | CPU max temp avg °C | GPU temp max °C | GPU clk avg MHz | Qwen ttft_ms p95 | Whisper rtf p95 | FaceDet inf_ms p95 | Landmark inf_ms p95 | KoELECTRA inf_ms p95 | TTS rtf p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-10 min | 3794 | 3652 | 1528 | 84.5 | 94.6 | 802 | 7332 | 0.434 | 5.012 | 4.436 | 14.07 | 0.3497 |
| 10-20 min | 3756 | 3577 | 1538 | 84.9 | 95.0 | 799 | 7343 | 0.4465 | 4.787 | 4.409 | 13.41 | 0.4038 |
| 20-30 min | 3754 | 3632 | 1538 | 85.0 | 95.0 | 802 | 7322 | 0.443 | 4.916 | 4.251 | 11.86 | 0.4103 |
| 30-40 min | 3738 | 3608 | 1543 | 85.0 | 94.6 | 800 | 7336 | 0.4457 | 4.94 | 4.287 | 12.94 | 0.3778 |
| 40-50 min | 3741 | 3586 | 1546 | 85.0 | 94.6 | 802 | 7329 | 0.4464 | 5.033 | 4.183 | 13.08 | 0.6261 |
| 50-60 min | 3701 | 3570 | 1540 | 85.0 | 94.6 | 802 | 7349 | 0.4441 | 5.135 | 4.083 | 13.04 | 0.3687 |

Linear fit over the whole measurement: MemAvailable -1.514 MB/min (-91 MB over 60 min); project RSS sum +0.249 MB/min.
