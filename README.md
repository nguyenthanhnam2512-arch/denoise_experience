# Denoise / Speech Enhancement — Thực nghiệm thực tế

Thực nghiệm đánh giá model **DeepFilterNet 3** trên audio YouTube thực tế,
đo lường bằng metric **DNSMOS P.835** (Microsoft, ICASSP 2022).

## Mục tiêu

Kiểm chứng hiệu quả của DeepFilterNet 3 trong bước **Denoise** của TTS Data Pipeline,
phục vụ xây dựng dataset training TTS chất lượng cao từ nguồn audio internet.

## Cấu trúc thư mục

```
denoise_experiment/
├── run_experiment.py              # Script chạy toàn bộ thực nghiệm
├── results.json                   # Kết quả DNSMOS + RTF (JSON)
├── sig_bak_ovr.onnx               # DNSMOS P.835 ONNX model (Microsoft DNS-Challenge)
├── audio_raw/
│   ├── 02_lecture_room.wav        # Bài giảng phòng (reverb + fan noise)
│   ├── 03_interview.wav           # Interview/podcast (tương đối sạch)
│   ├── 04_music_bgm.wav           # Video có background music
│   └── 05_outdoor_noise.wav       # Outdoor (ambient noise nặng nhất)
└── audio_enhanced/
    └── deepfilternet3/
        ├── 02_lecture_room_deepfilternet3.wav
        ├── 03_interview_deepfilternet3.wav
        ├── 04_music_bgm_deepfilternet3.wav
        └── 05_outdoor_noise_deepfilternet3.wav
```

## Kết quả tóm tắt

| File | BAK raw | BAK (DFN3) | Δ BAK | OVRL Δ | RTF (CPU) |
|------|---------|------------|-------|--------|-----------|
| 02_lecture_room | 1.809 | 3.343 | **+1.534** | +0.081 | 0.023× |
| 03_interview | 3.596 | 3.943 | **+0.347** | +0.312 | 0.023× |
| 04_music_bgm | 2.256 | 3.944 | **+1.688** | +0.046 | 0.024× |
| 05_outdoor_noise | 1.040 | 3.081 | **+2.041** | +0.135 | 0.023× |

> **BAK** = Background noise score (thang 1–5, cao = ít noise).  
> **RTF** = Real-Time Factor — 0.023 nghĩa là **43× nhanh hơn realtime** trên CPU.

## Cách chạy

### 1. Cài dependencies

```bash
pip install deepfilternet torchaudio soundfile librosa numpy onnxruntime
```

### 2. Chuẩn bị audio (yt-dlp + ffmpeg)

```bash
pip install yt-dlp imageio-ffmpeg

# Download YouTube audio
yt-dlp -x --audio-format wav --ffmpeg-location <ffmpeg_path> -o "audio_raw/my_audio.%(ext)s" <youtube_url>
```

### 3. Chạy thực nghiệm

```bash
python run_experiment.py
```

Script sẽ tự động:
- Tính SNR ước tính của từng file gốc
- Tải DNSMOS P.835 ONNX model (nếu chưa có)
- Chạy DeepFilterNet 3 (tự download model ~50MB)
- Tính DNSMOS trước/sau denoise
- In bảng kết quả + lưu `results.json`
- Lưu audio enhanced vào `audio_enhanced/deepfilternet3/`

## Môi trường thực nghiệm

| | |
|---|---|
| OS | Windows 10 |
| Hardware | CPU-only (không GPU) |
| Python | 3.11 |
| PyTorch | 2.11+cpu |
| DeepFilterNet | v3 (checkpoint epoch 120) |

## Tài liệu tham khảo

- **DeepFilterNet 3**: Schröter et al., *"DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio"*, Interspeech 2022. [arxiv.org/abs/2110.05588](https://arxiv.org/abs/2110.05588)
- **DNSMOS P.835**: Reddy et al. (Microsoft), *"DNSMOS P.835: A Non-Intrusive Perceptual Objective Speech Quality Metric"*, ICASSP 2022. [arxiv.org/abs/2110.01763](https://arxiv.org/abs/2110.01763)
- **DNS-Challenge** (ONNX model source): [github.com/microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge)
