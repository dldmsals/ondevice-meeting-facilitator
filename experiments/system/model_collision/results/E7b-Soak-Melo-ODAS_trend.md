# E7b-Soak-Melo-ODAS trend (10-minute windows of the measurement phase)

| window | MemAvailable avg MB | MemAvailable min MB | project RSS sum avg MB | CPU max temp avg °C | GPU temp max °C | GPU clk avg MHz | Qwen ttft_ms p95 | Whisper rtf p95 | FaceDet inf_ms p95 | Landmark inf_ms p95 | KoELECTRA inf_ms p95 | MeloTTS rtf p95 | ODAS cpu% p95 | ODAS lag_ms p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-10 min | 2015 | 1756 | 2962 | 91.2 | 94.6 | 792 | 7715 | 0.7706 | 6.935 | 6.452 | 14.53 | 6.374 | 40.2 | -15.1 |
| 10-20 min | 1981 | 1740 | 2974 | 91.3 | 94.6 | 793 | 7706 | 0.7859 | 6.372 | 6.657 | 15.41 | 6.314 | 40.2 | -15.76 |
| 20-30 min | 1981 | 1697 | 2965 | 91.6 | 95.0 | 791 | 7696 | 0.7901 | 6.618 | 6.685 | 13.68 | 6.417 | 39.34 | -15.9 |
| 30-40 min | 2001 | 1755 | 2946 | 91.5 | 94.6 | 792 | 7701 | 0.7987 | 6.789 | 6.816 | 14.57 | 6.39 | 40.9 | -16.06 |
| 40-50 min | 1980 | 1724 | 2951 | 91.7 | 95.0 | 788 | 7705 | 0.7978 | 6.9 | 6.832 | 15.73 | 6.444 | 39.6 | -16.1 |
| 50-60 min | 1942 | 1666 | 2946 | 91.9 | 95.0 | 788 | 7721 | 0.8182 | 6.876 | 6.901 | 14.67 | 6.416 | 39.66 | -15.9 |

Linear fit over the whole measurement: MemAvailable -0.921 MB/min (-55 MB over 60 min); project RSS sum -0.518 MB/min.
