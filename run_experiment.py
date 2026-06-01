# -*- coding: utf-8 -*-
"""
Thực nghiệm Denoise/Speech Enhancement
Bước 1: Chạy DeepFilterNet 3 trên test set
Bước 2: Đánh giá khách quan bằng DNSMOS P.835 (onnxruntime, tự tải model ONNX)
Bước 3: Đo RTF (Real-Time Factor)
Bước 4: Xuất bảng kết quả
"""

import sys, os, io, time, json, types, urllib.request
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# ──────────────────────────────────────────────
# PATCH: compatibility với torchaudio mới
# ──────────────────────────────────────────────
import torchaudio
_backend_mod = types.ModuleType("torchaudio.backend")
_common_mod  = types.ModuleType("torchaudio.backend.common")
from collections import namedtuple
_common_mod.AudioMetaData = namedtuple(
    "AudioMetaData", ["sample_rate","num_frames","num_channels","bits_per_sample","encoding"]
)
sys.modules["torchaudio.backend"]        = _backend_mod
sys.modules["torchaudio.backend.common"] = _common_mod

import numpy as np
import soundfile as sf
import torch

AUDIO_DIR   = os.path.join(os.path.dirname(__file__), "audio_raw")
OUT_BASE    = os.path.join(os.path.dirname(__file__), "audio_enhanced")
RESULTS_JSON = os.path.join(os.path.dirname(__file__), "results.json")

# ──────────────────────────────────────────────
# DNSMOS P.835 — dùng onnxruntime + model từ Microsoft DNS-Challenge
# ──────────────────────────────────────────────
DNSMOS_ONNX_URL = (
    "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/"
    "sig_bak_ovr.onnx"
)
DNSMOS_ONNX_PATH = os.path.join(os.path.dirname(__file__), "sig_bak_ovr.onnx")

def download_dnsmos_model():
    if os.path.exists(DNSMOS_ONNX_PATH):
        print("[DNSMOS] Model đã có sẵn.")
        return True
    print("[DNSMOS] Đang tải model ONNX (~1MB)...")
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(DNSMOS_ONNX_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as r, open(DNSMOS_ONNX_PATH, "wb") as f:
            f.write(r.read())
        print("[DNSMOS] Tải xong!")
        return True
    except Exception as e:
        print(f"[DNSMOS] Không tải được model: {e}")
        return False

def compute_dnsmos(wav_path):
    """Tính DNSMOS P.835 (SIG, BAK, OVRL) không cần reference audio."""
    if not os.path.exists(DNSMOS_ONNX_PATH):
        return None
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(DNSMOS_ONNX_PATH, providers=["CPUExecutionProvider"])
        audio, sr = sf.read(wav_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        # DNSMOS P.835 ONNX model expects exactly 9.01s = 144160 samples at 16kHz
        EXPECTED_LEN = 144160
        audio = audio.astype(np.float32)
        if len(audio) < EXPECTED_LEN:
            audio = np.pad(audio, (0, EXPECTED_LEN - len(audio)))
        # Slide over audio in 9.01s windows, average scores
        all_scores = []
        for start in range(0, max(1, len(audio) - EXPECTED_LEN + 1), EXPECTED_LEN):
            seg = audio[start:start + EXPECTED_LEN]
            if len(seg) < EXPECTED_LEN:
                seg = np.pad(seg, (0, EXPECTED_LEN - len(seg)))
            audio_seg = seg[np.newaxis, :]
            input_name = sess.get_inputs()[0].name
            out = sess.run(None, {input_name: audio_seg})[0]
            all_scores.append(out[0])
        out_avg = np.mean(all_scores, axis=0)
        # sig_bak_ovr.onnx output order: [SIG, BAK, OVRL]
        sig, bak, ovrl = float(out_avg[0]), float(out_avg[1]), float(out_avg[2])
        return {"SIG": round(sig,3), "BAK": round(bak,3), "OVRL": round(ovrl,3)}
    except Exception as e:
        print(f"  [DNSMOS ERR] {e}")
        return None

def snr_estimate(wav_path):
    """Ước tính SNR đơn giản: tỉ lệ năng lượng giọng vs noise (qua VAD thô)."""
    try:
        audio, sr = sf.read(wav_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        frame = int(sr * 0.02)
        energies = [np.sum(audio[i:i+frame]**2) for i in range(0, len(audio)-frame, frame)]
        if not energies:
            return None
        energies = sorted(energies)
        noise_energy = np.mean(energies[:max(1, len(energies)//5)]) + 1e-12
        signal_energy = np.mean(energies[len(energies)//2:]) + 1e-12
        snr = 10 * np.log10(signal_energy / noise_energy)
        return round(float(snr), 1)
    except:
        return None

# ──────────────────────────────────────────────
# MODULE: DeepFilterNet 3
# ──────────────────────────────────────────────
def run_deepfilternet(wav_files, out_dir):
    print("\n" + "="*60)
    print("CHẠY: DeepFilterNet 3")
    print("="*60)
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    try:
        from df import enhance, init_df
        model, df_state, _ = init_df()
        for wf in wav_files:
            name = os.path.splitext(os.path.basename(wf))[0]
            print(f"  [{name}] đang xử lý...")
            audio, sr = sf.read(wf)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio_tensor = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
            # Resample to model SR if needed
            model_sr = df_state.sr()
            if sr != model_sr:
                import torchaudio.functional as F
                audio_tensor = F.resample(audio_tensor, sr, model_sr)
            t0 = time.perf_counter()
            enhanced = enhance(model, df_state, audio_tensor)
            elapsed = time.perf_counter() - t0
            duration = audio_tensor.shape[-1] / sr
            rtf = elapsed / max(duration, 0.001)
            out_path = os.path.join(out_dir, f"{name}_deepfilternet3.wav")
            sf.write(out_path, enhanced.squeeze().numpy(), model_sr)
            results[name] = {
                "model": "DeepFilterNet3",
                "out_path": out_path,
                "duration_s": round(duration, 2),
                "process_time_s": round(elapsed, 3),
                "RTF": round(rtf, 4),
            }
            print(f"    ✓ Done | duration={duration:.1f}s | RTF={rtf:.4f} | saved: {os.path.basename(out_path)}")
    except Exception as e:
        print(f"  [ERROR] DeepFilterNet: {e}")
        import traceback; traceback.print_exc()
    return results

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    print("\n" + "█"*60)
    print("  THỰC NGHIỆM DENOISE / SPEECH ENHANCEMENT")
    print("  Dataset: 4 audio YouTube (lecture, interview, music, outdoor)")
    print("█"*60)

    wav_files = sorted([
        os.path.join(AUDIO_DIR, f)
        for f in os.listdir(AUDIO_DIR)
        if f.endswith(".wav")
    ])
    print(f"\n[INFO] Tìm thấy {len(wav_files)} file WAV:")
    for wf in wav_files:
        size_kb = os.path.getsize(wf) / 1024
        print(f"  - {os.path.basename(wf)} ({size_kb:.0f} KB)")

    # ── Bước 1: SNR gốc của từng file ──────────────
    print("\n[BƯỚC 1] Ước tính SNR của audio gốc (raw):")
    raw_snr = {}
    for wf in wav_files:
        name = os.path.splitext(os.path.basename(wf))[0]
        snr = snr_estimate(wf)
        raw_snr[name] = snr
        print(f"  {name}: SNR ≈ {snr} dB")

    # ── Bước 2: Tải DNSMOS model ────────────────────
    print("\n[BƯỚC 2] Chuẩn bị DNSMOS P.835 model:")
    dnsmos_ok = download_dnsmos_model()

    # ── Bước 3: DNSMOS raw ──────────────────────────
    print("\n[BƯỚC 3] DNSMOS P.835 trên audio GỐC (baseline):")
    raw_dnsmos = {}
    for wf in wav_files:
        name = os.path.splitext(os.path.basename(wf))[0]
        scores = compute_dnsmos(wf) if dnsmos_ok else None
        raw_dnsmos[name] = scores
        if scores:
            print(f"  {name}: SIG={scores['SIG']} BAK={scores['BAK']} OVRL={scores['OVRL']}")
        else:
            print(f"  {name}: DNSMOS không khả dụng")

    # ── Bước 4: Chạy DeepFilterNet ──────────────────
    dfn_out_dir = os.path.join(OUT_BASE, "deepfilternet3")
    dfn_results = run_deepfilternet(wav_files, dfn_out_dir)

    # ── Bước 5: DNSMOS enhanced ─────────────────────
    print("\n[BƯỚC 5] DNSMOS P.835 sau khi DENOISE (DeepFilterNet 3):")
    enhanced_dnsmos = {}
    for name, info in dfn_results.items():
        scores = compute_dnsmos(info["out_path"]) if dnsmos_ok else None
        enhanced_dnsmos[name] = scores
        if scores:
            print(f"  {name}: SIG={scores['SIG']} BAK={scores['BAK']} OVRL={scores['OVRL']}")

    # ── Bước 6: In bảng kết quả tổng hợp ────────────
    print("\n" + "="*80)
    print("BẢNG KẾT QUẢ TỔNG HỢP — DeepFilterNet 3 vs Raw")
    print("="*80)
    header = f"{'File':<28} {'SNR_raw':>8} {'OVRL_raw':>9} {'OVRL_dfn3':>10} {'Δ OVRL':>8} {'RTF':>8}"
    print(header)
    print("-"*80)

    final = []
    for wf in wav_files:
        name = os.path.splitext(os.path.basename(wf))[0]
        snr_r  = raw_snr.get(name)
        ov_raw = raw_dnsmos[name]["OVRL"]  if raw_dnsmos.get(name) else None
        ov_dfn = enhanced_dnsmos[name]["OVRL"] if enhanced_dnsmos.get(name) else None
        rtf    = dfn_results[name]["RTF"]  if dfn_results.get(name) else None
        delta  = round(ov_dfn - ov_raw, 3) if (ov_dfn and ov_raw) else None
        row = {
            "file": name,
            "snr_raw_dB": snr_r,
            "dnsmos_raw": raw_dnsmos.get(name),
            "dnsmos_dfn3": enhanced_dnsmos.get(name),
            "delta_ovrl": delta,
            "rtf": rtf,
        }
        final.append(row)
        print(f"{name:<28} {str(snr_r):>8} {str(ov_raw):>9} {str(ov_dfn):>10} {str(delta):>8} {str(rtf):>8}")

    print("="*80)
    print("\nGhi chú:")
    print("  - OVRL: Overall MOS (thang 1–5, càng cao càng tốt)")
    print("  - Δ OVRL: mức cải thiện sau denoise (DeepFilterNet3 vs Raw)")
    print("  - RTF < 1.0 = xử lý nhanh hơn realtime (tốt cho batch pipeline)")
    print("  - SNR ước tính bằng phương pháp năng lượng (không cần reference)")

    # ── Lưu kết quả JSON ────────────────────────────
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print(f"\n[XONG] Kết quả lưu tại: {RESULTS_JSON}")
    print(f"[XONG] Audio enhanced lưu tại: {dfn_out_dir}")

if __name__ == "__main__":
    main()
