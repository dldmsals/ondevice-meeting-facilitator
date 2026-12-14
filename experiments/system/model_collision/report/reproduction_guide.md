# Reproduction Guide — RUBIK Pi 3 model collision benchmark

All commands run on the board as user `ubuntu`, from the project root:

```bash
cd ~/rubik-model-collision
```

The existing Qwen setup is used read-only: `~/dev/llm/llama.cpp/build/bin/llama-server` and
`~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf` with the original arguments `-ngl 99 -c 4096`.
The benchmark starts its own llama-server on port **8090** and stops only that instance.

## 1. Environments

| venv | purpose | packages |
|---|---|---|
| `.venv` | runtime for all Python benchmarks | numpy, pyarrow, pillow, sherpa-onnx |
| `.venv-convert` | one-time KoELECTRA → TFLite conversion only | tensorflow 2.21, tf-keras 2.21, transformers<5, torch (CPU) |
| `.venv-melo` | failed MeloTTS install attempt (kept for the record) | — |

```bash
source .venv/bin/activate      # optional; scripts call .venv/bin/python directly
```

System packages were not changed. The TFLite runtime (`libtensorflowlite_c 2.16.1`), the QNN TFLite delegate
(`/usr/lib/libQnnTFLiteDelegate.so`, QAIRT 2.46) and `benchmark_model` were already installed.

## 2. Rebuilding models and data (only needed on a fresh board)

```bash
# whisper.cpp (CPU build inside the project)
git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git models/whisper.cpp
cmake -S models/whisper.cpp -B models/whisper.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build models/whisper.cpp/build -j6 --target whisper-cli
mkdir -p models/whisper_models && for m in base-q5_1 small-q5_1; do
  curl -L -o models/whisper_models/ggml-$m.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-$m.bin; done

# Vision: Qualcomm AI Hub MediaPipe-Face-Detection v0.63.0 (TFLite w8a8 and float)
U=https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/mediapipe_face/releases/v0.63.0
for p in w8a8 float; do curl -L -o /tmp/mf-$p.zip $U/mediapipe_face-tflite-$p.zip; unzip -o /tmp/mf-$p.zip -d models/vision/$p; done

# Korean speech: Zeroth-Korean test parquet (CC BY 4.0) -> 30 s / 60 s WAV (16 kHz mono PCM16)
curl -L -o data/raw/zeroth_test.parquet https://huggingface.co/datasets/Bingsu/zeroth-korean/resolve/main/data/test-00000-of-00001-a41b955a631e582e.parquet
.venv/bin/python src/make_korean_audio.py       # -> data/audio/korean_meeting_{30,60}s.wav (+ .json source rows)

# Meeting video: AVA ActiveSpeaker val video z-fsLpGHq6o, 1460-1520 s (only this range is fetched)
ffmpeg -nostdin -ss 1460 -i https://s3.amazonaws.com/ava-dataset/trainval/z-fsLpGHq6o.mkv -t 60 -an -vf fps=25 \
  -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p data/video/meeting_faces_60s.mp4
.venv/bin/python src/make_face_crops.py          # -> data/images/face_01..06.jpg

# KoELECTRA inputs and conversion
python3 src/make_koelectra_inputs.py data/text/koelectra_inputs.json
.venv-convert/bin/python src/convert_koelectra.py   # -> models/koelectra/*.tflite, vocab.txt
.venv/bin/python src/check_koelectra_outputs.py     # logits sanity check per backend

# TTS (MeloTTS blocked, see report): sherpa-onnx + mimic3 ko_KO kss_low VITS
.venv/bin/pip install sherpa-onnx
curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-mimic3-ko_KO-kss_low.tar.bz2 | tar xj -C models/tts
```

Model checksums: `results/model_checksums.txt`.

## 3. Monitor only

```bash
scripts/monitor_system.sh logs/system/manual manual 60     # out_dir exp_id duration_s (0 = until killed)
```
Writes `system_metrics.csv`, `process_metrics.csv`, `thermal_metrics.csv`, `dmesg_oom.log`.

## 4. Single-model benchmarks (standalone)

Common arguments: `--mode realistic|stress|stress2 --duration <s> --warmup <s> --start-at <epoch> --exp-id <id> --out <csv>`.

```bash
scripts/run_qwen_benchmark.sh realistic 300 manual logs/baseline/manual          # Qwen GPU (llama-server :8090)
scripts/run_whisper_benchmark.sh realistic 300 manual logs/baseline/manual 0 0 base   # or ... small
.venv/bin/python src/face_detection_benchmark.py --mode realistic --duration 300 --out logs/baseline/manual/face_detection.csv
.venv/bin/python src/face_landmark_benchmark.py  --mode realistic --duration 300 --out logs/baseline/manual/face_landmark.csv
.venv/bin/python src/koelectra_benchmark.py      --mode realistic --duration 300 --out logs/baseline/manual/koelectra.csv
.venv/bin/python src/tts_benchmark.py            --mode realistic --duration 300 --out logs/baseline/manual/tts.csv
# backend override for vision/KoELECTRA: --backend cpu (TFLite CPU) ; default htp
```

HTP delegation check with the stock TFLite tool:
```bash
benchmark_model --graph=models/koelectra/koelectra_small_seq128_int8.tflite \
  --external_delegate_path=/usr/lib/libQnnTFLiteDelegate.so --external_delegate_options='backend_type:htp'
# look for: "Replacing N out of N node(s) with delegate (TfLiteQnnDelegate)"
```

## 5. Experiments

```bash
scripts/run_baseline_experiments.sh 300 120 "qwen whisper whisper_small fd fl ke tts" 300   # E0 + E1
scripts/run_core_concurrent_experiment.sh E2 600 120     # Qwen + Whisper + FaceDet + FaceLandmark
scripts/run_core_concurrent_experiment.sh E3 600 120     # FaceDet + FaceLandmark + KoELECTRA (HTP)
scripts/run_core_concurrent_experiment.sh E4 600 120     # Whisper + TTS (CPU)
scripts/run_core_concurrent_experiment.sh P1 300 60      # pairwise P1..P5 (P6 ODAS: optional_blocked)
scripts/run_full_realistic_experiment.sh 1800 120 E5-FullRealistic
scripts/run_stress_experiment.sh 600 0                   # E6, aborts at >=100 C / OOM / crash
scripts/run_full_realistic_experiment.sh 3600 120 E7-Soak
# unattended chains with 120 s cool-downs (as actually run):
nohup setsid scripts/run_sequence.sh "baseline E2 E3 E4 E5" > logs/run_sequence.log 2>&1 &
MEAS_OVERRIDE=300 nohup setsid scripts/run_sequence.sh "P1 P2 P3 P4 P5 E6 E7" > logs/run_sequence2.log 2>&1 &
# affinity follow-up: A1 Whisper alone on cpu4-7 (A78), A2 on cpu0-3 (A55), E8 = E5 load with Whisper on cpu4-7
nohup setsid scripts/run_affinity_experiments.sh 180 600 > logs/run_affinity.log 2>&1 &
# single-model pinning: WHISPER_TASKSET=4-7 scripts/run_whisper_benchmark.sh ...
```

Each experiment directory `logs/<baseline|concurrent|stress>/<EXP_ID>/` contains:
`env_snapshot.txt` (start state, `start_at` barrier, `abort_reason`), `pids.txt`, `status.csv` (exit codes),
per-model `<name>.stdout.log` / `<name>.stderr.log` (backend evidence), per-model CSVs, `qwen_server.log`,
`qwen_backend.txt` and `system/` monitor CSVs.

## 6. Stop everything

```bash
scripts/stop_all_experiments.sh
```
Kills the recorded process groups, project Python benchmarks, whisper-cli and the llama-server on port 8090 only.

## 7. Analysis and report data

```bash
.venv/bin/python src/analyze_results.py
```
Regenerates `results/summary.json`, `results/analysis.md` and `report/model_collision_summary.csv` from the logs
(measurement phase only, warmup excluded). `pass_fail` is `baseline` for E1 rows, `stress-only` for E6 (criteria
result kept in notes) and `diagnostic` for the A1/A2 affinity runs.

```bash
.venv/bin/python src/soak_trend.py E7-Soak            # -> results/E7-Soak_trend.md (10-min windows, memory slope)
.venv/bin/python src/soak_trend.py E5-FullRealistic
```
`report/model_collision_report.md` is written by hand from these generated files; after re-running experiments,
regenerate them and update the numbers in the report.

## 8. Extended run: MeloTTS Korean and ODAS (report §24)

Prerequisites installed with user approval: `sudo apt install libmecab-dev libfftw3-dev libconfig-dev libasound2-dev libpulse-dev`.

```bash
# ODAS
git clone --depth 1 https://github.com/introlab/odas.git models/odas
cmake -S models/odas -B models/odas/build -DCMAKE_BUILD_TYPE=Release && cmake --build models/odas/build -j4
# 4-channel input: AMI ES2002a Array1 mics 01/03/05/07, 300-360 s -> data/audio/ami_4ch_60s.raw (s16le, 4ch, 16 kHz)
B=https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/audio/ES2002a.Array1
for c in 01 03 05 07; do ffmpeg -nostdin -ss 300 -i $B-$c.wav -t 60 -ac 1 -ar 16000 -c:a pcm_s16le /tmp/ami_$c.wav; done
ffmpeg -i /tmp/ami_01.wav -i /tmp/ami_03.wav -i /tmp/ami_05.wav -i /tmp/ami_07.wav -filter_complex amerge=inputs=4 -f s16le data/audio/ami_4ch_60s.raw

# MeloTTS (relaxed pins; the pinned install fails on Python 3.12)
.venv-melo/bin/pip install --no-deps git+https://github.com/myshell-ai/MeloTTS.git
.venv-melo/bin/pip install txtsplit cached_path "transformers>=4.44,<5" num2words unidic_lite mecab-python3 fugashi pykakasi \
  g2p_en anyascii jamo g2pkk librosa pydub eng_to_ipa inflect unidecode pypinyin cn2an jieba langid tqdm loguru "gruut[de,es,fr]" python-mecab-ko

# experiments: E1-MeloTTS E1-ODAS P6 E4b E5b E6b E7b
nohup setsid scripts/run_extended_experiments.sh > logs/run_extended.log 2>&1 &
.venv/bin/python src/analyze_results.py && .venv/bin/python src/soak_trend.py E7b-Soak-Melo-ODAS
```
Single runs: `src/melotts_benchmark.py` (run with `.venv-melo/bin/python`, `MELO_THREADS` default 4) and
`src/odas_benchmark.py` (config template `configs/odas_ami_4mic.cfg.in`, FIFO input, CSV per second: lag_ms, odas_cpu_pct).
