# E5-FullRealistic trend (10-minute windows of the measurement phase)

| window | MemAvailable avg MB | MemAvailable min MB | project RSS sum avg MB | CPU max temp avg °C | GPU temp max °C | GPU clk avg MHz | Qwen ttft_ms p95 | Whisper rtf p95 | FaceDet inf_ms p95 | Landmark inf_ms p95 | KoELECTRA inf_ms p95 | TTS rtf p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-10 min | 3830 | 3674 | 1522 | 83.8 | 94.6 | 802 | 7300 | 0.4316 | 5.049 | 3.803 | 11.17 | 0.3513 |
| 10-20 min | 3814 | 3656 | 1537 | 84.9 | 94.6 | 802 | 7334 | 0.4415 | 5.32 | 3.849 | 12.59 | 0.3554 |
| 20-30 min | 3817 | 3639 | 1541 | 85.1 | 95.0 | 800 | 7326 | 0.4457 | 5.303 | 3.92 | 11.31 | 0.3497 |

Linear fit over the whole measurement: MemAvailable -0.543 MB/min (-16 MB over 30 min); project RSS sum +0.892 MB/min.
