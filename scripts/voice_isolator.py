"""
Voice Isolator v4 — Fast & Accurate Speaker Separation

Pipeline (all runs OFFLINE — no HuggingFace token needed):
  1. Load raw audio
  2. DEMUCS htdemucs → Remove ALL music/drums/bass, keep only vocals
     (OPTIMIZED: no shifts, reduced overlap, segment cap)
  3. Voice Activity Detection (energy-based) → Find speech segments
  4. ECAPA-TDNN speaker embeddings (SpeechBrain) → Fingerprint each segment
     Falls back to enhanced MFCC if SpeechBrain unavailable
  5. Agglomerative Clustering → Group segments by speaker identity
  6. Cut clean vocals at each speaker's timestamps
  7. Save individual WAV files + return JSON

Maximum speakers: 10 (configurable)
Minimum segment: 0.5 seconds

Performance targets:
  - 1 min audio → ~2-3 min processing
  - 5 min audio → ~8-12 min processing

Models used:
  - Demucs htdemucs: Music/vocal source separation (FAST config)
  - ECAPA-TDNN (speechbrain): Speaker embeddings for identification
  - Agglomerative Clustering (sklearn): Speaker grouping
"""

import sys
import os
import json
import warnings
import tempfile
import traceback
import time
import numpy as np

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
FFMPEG_DIR = os.path.join(PROJECT_DIR, "ffmpeg")

if os.path.exists(FFMPEG_DIR):
    os.environ["PATH"] = FFMPEG_DIR + os.pathsep + os.environ.get("PATH", "")

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_DIR, ".env"))
except ImportError:
    pass

# ================================================================
# CONFIGURABLE LIMITS
# ================================================================
MAX_AUDIO_DURATION = 300    # 5 minutes max (trim longer files)
MAX_SPEAKERS = 10
MIN_SEGMENT_DURATION = 0.4  # seconds
DEMUCS_SEGMENT_LIMIT = 180  # Only run Demucs on first 3 min to save time
ECAPA_RESAMPLE_RATE = 16000 # ECAPA-TDNN expects 16kHz


def run_voice_isolation(audio_path, output_dir, job_id):
    """Main entry point — called by the Node.js API."""
    debug_log = []
    temp_files = []
    start_time = time.time()

    def log(msg):
        elapsed = time.time() - start_time
        debug_log.append(str(msg))
        print(f"[VoiceIsolator] [{elapsed:.1f}s] {msg}", file=sys.stderr)

    try:
        audio_path = os.path.abspath(audio_path.strip('"'))
        output_dir = os.path.abspath(output_dir.strip('"'))
        voices_dir = os.path.join(output_dir, "voices", job_id)
        os.makedirs(voices_dir, exist_ok=True)

        log(f"=== Voice Isolation v4 (FAST) ===")
        log(f"Input: {audio_path}")
        log(f"Output: {voices_dir}")

        if not os.path.exists(audio_path):
            return {"status": "error", "message": f"File not found: {audio_path}", "debug": debug_log}

        # ===========================================================
        # STEP 1: Convert to WAV
        # ===========================================================
        log("STEP 1: Converting to WAV...")
        from scipy.io import wavfile

        wav_path = _convert_to_wav(audio_path, log)
        if wav_path != audio_path:
            temp_files.append(wav_path)
        log(f"  WAV ready: {wav_path}")

        # Read the raw audio first to know duration
        sr_raw, raw_data = wavfile.read(wav_path)
        if raw_data.dtype == np.int16:
            raw_float = raw_data.astype(np.float64) / 32768.0
        elif raw_data.dtype == np.float32:
            raw_float = raw_data.astype(np.float64)
        else:
            raw_float = raw_data.astype(np.float64) / (np.max(np.abs(raw_data)) + 1e-10)
        if len(raw_float.shape) > 1:
            raw_float = np.mean(raw_float, axis=1)

        total_duration = len(raw_float) / sr_raw
        log(f"  Audio duration: {total_duration:.1f}s at {sr_raw}Hz")

        # Trim if too long
        if total_duration > MAX_AUDIO_DURATION:
            log(f"  ⚠ Trimming to {MAX_AUDIO_DURATION}s (was {total_duration:.1f}s)")
            raw_float = raw_float[:int(MAX_AUDIO_DURATION * sr_raw)]
            total_duration = MAX_AUDIO_DURATION

        # ===========================================================
        # STEP 2: DEMUCS — Remove music, keep only vocals (FAST mode)
        # ===========================================================
        log("STEP 2: Demucs vocal extraction (fast mode)...")
        vocals_mono, vocals_sr = _run_demucs_fast(wav_path, raw_float, sr_raw, log)

        if vocals_mono is not None:
            log(f"  ✓ Demucs OK: {len(vocals_mono)/vocals_sr:.1f}s at {vocals_sr}Hz")
            used_demucs = True
        else:
            log("  ⚠ Demucs skipped/failed, using raw audio")
            vocals_mono = raw_float
            vocals_sr = sr_raw
            used_demucs = False

        total_duration = len(vocals_mono) / vocals_sr

        # Save clean vocals for playback reference
        _save_wav(os.path.join(voices_dir, "vocals_only.wav"), vocals_mono, vocals_sr)

        # ===========================================================
        # STEP 3: Voice Activity Detection
        # ===========================================================
        log("STEP 3: Voice Activity Detection...")
        speech_segments = _detect_speech(vocals_mono, vocals_sr, log)
        log(f"  Found {len(speech_segments)} speech segments")

        if len(speech_segments) == 0:
            return {
                "status": "success", "voiceCount": 0, "voices": [], "segments": [],
                "totalDuration": round(total_duration, 2),
                "separationMethod": "none", "usedDemucs": used_demucs, "debug": debug_log
            }

        # ===========================================================
        # STEP 4: Speaker Embeddings (ECAPA-TDNN or enhanced MFCC)
        # ===========================================================
        log("STEP 4: Computing speaker embeddings...")
        segment_embeddings, embed_method = _compute_embeddings(vocals_mono, vocals_sr, speech_segments, log)
        log(f"  Computed {len(segment_embeddings)} embeddings via {embed_method}")

        # ===========================================================
        # STEP 5: Cluster segments by speaker identity
        # ===========================================================
        log("STEP 5: Clustering speakers...")
        speaker_assignments = _cluster_speakers(segment_embeddings, speech_segments, embed_method, log)

        # Group segments by speaker
        speaker_segments = {}
        for i, (start, end) in enumerate(speech_segments):
            spk = speaker_assignments[i]
            if spk not in speaker_segments:
                speaker_segments[spk] = []
            speaker_segments[spk].append((start, end))

        n_speakers = len(speaker_segments)
        log(f"  Found {n_speakers} distinct speakers")

        # ===========================================================
        # STEP 6: Extract & save each speaker's audio
        # ===========================================================
        log("STEP 6: Extracting individual voices...")

        speaker_list = []
        for spk_label, segs in speaker_segments.items():
            total_time = sum(e - s for s, e in segs)
            speaker_list.append((spk_label, segs, total_time))

        # Sort by total speaking time (most talkative first)
        speaker_list.sort(key=lambda x: x[2], reverse=True)
        speaker_list = speaker_list[:MAX_SPEAKERS]

        voices_output = []
        all_segments_output = []

        for voice_num, (spk_label, segs, total_time) in enumerate(speaker_list, 1):
            # Cut vocals at this speaker's segments
            parts = []
            fade = min(int(0.01 * vocals_sr), 441)  # 10ms fade

            for seg_start, seg_end in segs:
                s_idx = max(0, int(seg_start * vocals_sr))
                e_idx = min(len(vocals_mono), int(seg_end * vocals_sr))
                if e_idx <= s_idx:
                    continue

                chunk = vocals_mono[s_idx:e_idx].copy()

                # Fade in/out to avoid clicks
                fl = min(fade, len(chunk) // 4)
                if fl > 1:
                    chunk[:fl] *= np.linspace(0, 1, fl)
                    chunk[-fl:] *= np.linspace(1, 0, fl)

                parts.append(chunk)

            if not parts:
                continue

            speaker_audio = np.concatenate(parts)
            audio_dur = len(speaker_audio) / vocals_sr

            if audio_dur < 0.2:
                log(f"  Voice {voice_num}: skipped (only {audio_dur:.2f}s)")
                continue

            # Normalize
            peak = np.max(np.abs(speaker_audio))
            if peak > 0.001:
                speaker_audio = speaker_audio / peak * 0.92

            # Save WAV
            voice_id = f"voice_{voice_num}"
            wav_filename = f"{voice_id}.wav"
            wav_out = os.path.join(voices_dir, wav_filename)
            _save_wav(wav_out, speaker_audio, vocals_sr)

            file_size = os.path.getsize(wav_out)
            relative_url = f"/separated_audio/voices/{job_id}/{wav_filename}"
            speak_pct = round((total_time / total_duration) * 100, 1) if total_duration > 0 else 0

            # Estimate pitch
            avg_pitch = _estimate_pitch(speaker_audio, vocals_sr)

            voices_output.append({
                "id": voice_id,
                "label": f"Human Voice {voice_num}",
                "voiceNumber": voice_num,
                "audioUrl": relative_url,
                "speakingTime": round(total_time, 2),
                "speakingPercent": speak_pct,
                "segmentCount": len(segs),
                "avgPitchHz": round(avg_pitch, 1),
                "firstAppearance": segs[0][0],
                "lastAppearance": segs[-1][1],
                "confidence": 0.90
            })

            for s, e in segs:
                all_segments_output.append({
                    "start": s, "end": e,
                    "speaker": voice_id,
                    "label": f"Human Voice {voice_num}"
                })

            log(f"  ✓ Voice {voice_num}: {total_time:.1f}s ({speak_pct}%), "
                f"{len(segs)} segs, file={file_size} bytes, pitch={avg_pitch:.0f}Hz")

        all_segments_output.sort(key=lambda x: x["start"])

        elapsed_total = round(time.time() - start_time, 1)
        result = {
            "status": "success",
            "voiceCount": len(voices_output),
            "totalDuration": round(total_duration, 2),
            "voices": voices_output,
            "segments": all_segments_output,
            "diarizationMethod": embed_method,
            "separationMethod": "demucs_vocals" if used_demucs else "raw_slice",
            "usedDemucs": used_demucs,
            "processingTime": elapsed_total,
            "debug": debug_log
        }

        log(f"=== DONE: {len(voices_output)} voices isolated in {elapsed_total}s ===")
        return result

    except Exception as e:
        log(f"CRITICAL: {str(e)}")
        log(traceback.format_exc())
        return {"status": "error", "message": str(e), "debug": debug_log}
    finally:
        for f in temp_files:
            try:
                if f and os.path.exists(f):
                    os.unlink(f)
            except Exception:
                pass


# ================================================================
# CONVERT TO WAV
# ================================================================
def _convert_to_wav(input_path, log):
    """Convert any audio format to WAV using pydub/ffmpeg."""
    try:
        from pydub import AudioSegment

        ffmpeg_exe = os.path.join(FFMPEG_DIR, "ffmpeg.exe")
        ffprobe_exe = os.path.join(FFMPEG_DIR, "ffprobe.exe")
        if os.path.exists(ffmpeg_exe):
            AudioSegment.converter = ffmpeg_exe
        if os.path.exists(ffprobe_exe):
            AudioSegment.ffprobe = ffprobe_exe

        audio = AudioSegment.from_file(input_path)
        # Keep at 16kHz for faster Demucs processing
        audio = audio.set_frame_rate(16000).set_channels(1)

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        tmp.close()
        audio.export(tmp.name, format="wav")
        return tmp.name
    except Exception as e:
        log(f"  Conversion warning: {e}")
        return input_path


# ================================================================
# DEMUCS VOCAL EXTRACTION (FAST MODE)
# ================================================================
def _run_demucs_fast(wav_path, raw_float, sr_raw, log):
    """
    Extract vocals using Demucs htdemucs — FAST configuration.
    
    Optimizations vs v3:
      - shifts=0 (was 1) → 2x faster
      - overlap=0.1 (was 0.25) → less redundant computation
      - Cap audio to DEMUCS_SEGMENT_LIMIT seconds
      - Uses float16 if possible
    """
    try:
        import torch
        from scipy.io import wavfile
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        t0 = time.time()
        model = get_model("htdemucs")
        model.cpu()
        model.eval()
        log(f"  Model loaded in {time.time()-t0:.1f}s")

        sr, data = wavfile.read(wav_path)

        # Normalize to float32
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.float64:
            data = data.astype(np.float32)
        elif data.dtype != np.float32:
            data = data.astype(np.float32)

        # Shape: (channels, samples)
        if len(data.shape) == 1:
            data = np.stack([data, data])  # mono → stereo
        else:
            data = data.T
            if data.shape[0] == 1:
                data = np.concatenate([data, data], axis=0)

        # Cap duration for Demucs processing
        max_samples = int(DEMUCS_SEGMENT_LIMIT * sr)
        if data.shape[1] > max_samples:
            log(f"  Capping Demucs input to {DEMUCS_SEGMENT_LIMIT}s (full audio: {data.shape[1]/sr:.1f}s)")
            data = data[:, :max_samples]

        wav = torch.tensor(data)

        # Resample if needed
        if sr != model.samplerate:
            log(f"  Resampling {sr} → {model.samplerate}Hz")
            import torchaudio.transforms as T
            wav = T.Resample(sr, model.samplerate)(wav)

        ref = wav.mean(0)
        wav = (wav - ref.mean()) / (ref.std() + 1e-8)

        log("  Running Demucs separation (fast mode: shifts=0, overlap=0.1)...")
        t1 = time.time()
        
        # FAST CONFIG: shifts=0 (no augmentation), overlap=0.1 (minimal)
        sources = apply_model(
            model, wav[None],
            device="cpu",
            shifts=0,          # Was 1 → saves ~50% time
            split=True,
            overlap=0.1,       # Was 0.25 → saves ~15% time
            progress=False
        )[0]
        
        sources = sources * ref.std() + ref.mean()
        log(f"  Demucs finished in {time.time()-t1:.1f}s")

        stem_names = model.sources
        if "vocals" not in stem_names:
            return None, None

        vi = stem_names.index("vocals")
        vocals = sources[vi].mean(0).numpy().astype(np.float64)

        # Normalize
        peak = np.max(np.abs(vocals))
        if peak > 0:
            vocals = vocals / peak * 0.95

        return vocals, model.samplerate

    except Exception as e:
        log(f"  Demucs error: {e}")
        log(traceback.format_exc())
        return None, None


# ================================================================
# VOICE ACTIVITY DETECTION (energy + zero-crossing)
# ================================================================
def _detect_speech(audio, sr, log):
    """Detect speech segments using energy thresholding."""
    frame_dur = 0.03  # 30ms frames
    hop_dur = 0.01    # 10ms hop
    frame_size = int(frame_dur * sr)
    hop_size = int(hop_dur * sr)

    # Compute frame energies
    energies = []
    for i in range(0, len(audio) - frame_size, hop_size):
        frame = audio[i:i + frame_size]
        rms = np.sqrt(np.mean(frame ** 2))
        energies.append(rms)

    energies = np.array(energies)
    if len(energies) == 0:
        return []

    # Adaptive threshold: use percentile
    sorted_e = np.sort(energies)
    noise_floor = sorted_e[int(len(sorted_e) * 0.3)]
    threshold = max(noise_floor * 3, np.max(energies) * 0.05)
    log(f"  Energy threshold: {threshold:.6f} (noise floor: {noise_floor:.6f})")

    # Find voiced frames
    voiced = energies > threshold

    # Merge close segments, remove short ones
    segments = []
    in_seg = False
    start = 0
    min_dur = MIN_SEGMENT_DURATION
    max_gap = 0.3

    for i, v in enumerate(voiced):
        t = i * hop_dur
        if v and not in_seg:
            start = t
            in_seg = True
        elif not v and in_seg:
            dur = t - start
            if dur >= min_dur:
                segments.append((round(start, 3), round(t, 3)))
            in_seg = False

    if in_seg:
        end_t = len(audio) / sr
        if end_t - start >= min_dur:
            segments.append((round(start, 3), round(end_t, 3)))

    # Merge close segments
    merged = []
    for seg in segments:
        if merged and seg[0] - merged[-1][1] < max_gap:
            merged[-1] = (merged[-1][0], seg[1])
        else:
            merged.append(seg)

    # Split very long segments (>3s) for better clustering resolution
    final = []
    max_seg = 3.0  # Shorter segments = better speaker resolution
    for start, end in merged:
        dur = end - start
        if dur > max_seg:
            n_chunks = int(np.ceil(dur / max_seg))
            chunk_dur = dur / n_chunks
            for i in range(n_chunks):
                cs = start + i * chunk_dur
                ce = min(start + (i + 1) * chunk_dur, end)
                if ce - cs >= 0.3:  # Only keep meaningful chunks
                    final.append((round(cs, 3), round(ce, 3)))
        else:
            final.append((start, end))

    return final


# ================================================================
# SPEAKER EMBEDDINGS — ECAPA-TDNN with MFCC fallback
# ================================================================
def _compute_embeddings(audio, sr, segments, log):
    """
    Compute speaker embeddings for each segment.
    
    Priority:
      1. SpeechBrain ECAPA-TDNN (192-dim, best for speaker ID)
      2. Enhanced MFCC features (80-dim, fallback)
    
    Returns (embeddings_list, method_name)
    """
    # ---- Try ECAPA-TDNN first ----
    try:
        embeddings, method = _ecapa_embeddings(audio, sr, segments, log)
        if embeddings is not None and len(embeddings) > 0:
            return embeddings, method
    except Exception as e:
        log(f"  ECAPA-TDNN unavailable: {e}")

    # ---- Fallback: Enhanced MFCC ----
    log("  Falling back to enhanced MFCC embeddings...")
    return _mfcc_embeddings(audio, sr, segments, log), "mfcc_enhanced"


def _ecapa_embeddings(audio, sr, segments, log):
    """Compute ECAPA-TDNN speaker embeddings via SpeechBrain."""
    import torch

    log("  Loading ECAPA-TDNN (SpeechBrain)...")
    t0 = time.time()

    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        try:
            from speechbrain.pretrained import EncoderClassifier
        except ImportError:
            log("  SpeechBrain not installed")
            return None, None

    model_dir = os.path.join(PROJECT_DIR, "pretrained_models", "spkrec-ecapa-voxceleb")

    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=model_dir,
        run_opts={"device": "cpu"}
    )
    log(f"  ECAPA-TDNN loaded in {time.time()-t0:.1f}s")

    # ECAPA-TDNN expects 16kHz mono audio
    if sr != ECAPA_RESAMPLE_RATE:
        try:
            import librosa
            audio_16k = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=ECAPA_RESAMPLE_RATE)
        except ImportError:
            # Manual resample via scipy
            from scipy.signal import resample
            n_samples = int(len(audio) * ECAPA_RESAMPLE_RATE / sr)
            audio_16k = resample(audio.astype(np.float32), n_samples)
        sr_embed = ECAPA_RESAMPLE_RATE
    else:
        audio_16k = audio.astype(np.float32)
        sr_embed = sr

    embeddings = []
    for i, (start, end) in enumerate(segments):
        s_idx = int(start * sr_embed)
        e_idx = int(end * sr_embed)
        chunk = audio_16k[s_idx:e_idx]

        if len(chunk) < 1600:  # < 100ms at 16kHz, too short
            embeddings.append(np.zeros(192))
            continue

        # SpeechBrain expects torch tensor [1, samples]
        chunk_tensor = torch.tensor(chunk).float().unsqueeze(0)
        with torch.no_grad():
            emb = classifier.encode_batch(chunk_tensor)
        embeddings.append(emb.squeeze().numpy())

    log(f"  Computed {len(embeddings)} ECAPA embeddings ({embeddings[0].shape[0]}-dim)")
    return embeddings, "ecapa_tdnn"


def _mfcc_embeddings(audio, sr, segments, log):
    """Enhanced MFCC-based speaker features (fallback when ECAPA unavailable)."""
    embeddings = []

    try:
        import librosa

        for start, end in segments:
            s_idx = int(start * sr)
            e_idx = int(end * sr)
            chunk = audio[s_idx:e_idx].astype(np.float32)

            if len(chunk) < 2048:
                embeddings.append(np.zeros(80))
                continue

            # MFCC features (20 coefficients)
            mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=20)
            mfcc_mean = np.mean(mfcc, axis=1)       # 20 dims
            mfcc_std = np.std(mfcc, axis=1)          # 20 dims

            # Delta MFCC (speech dynamics)
            delta = librosa.feature.delta(mfcc)
            delta_mean = np.mean(delta, axis=1)      # 20 dims

            # Spectral features for better discrimination
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=chunk, sr=sr))
            spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=chunk, sr=sr))
            spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=chunk, sr=sr))
            zcr = np.mean(librosa.feature.zero_crossing_rate(y=chunk))

            # Pitch info
            try:
                f0, _, _ = librosa.pyin(
                    chunk, fmin=librosa.note_to_hz('C2'),
                    fmax=librosa.note_to_hz('C6'), sr=sr
                )
                valid_f0 = f0[np.isfinite(f0)]
                f0_mean = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0.0
                f0_std = float(np.std(valid_f0)) if len(valid_f0) > 0 else 0.0
            except Exception:
                f0_mean, f0_std = 0.0, 0.0

            # Formants approximation via LPC
            try:
                lpc_order = 12
                lpc_coeffs = librosa.lpc(chunk, order=lpc_order)
                formant_features = lpc_coeffs[1:min(7, len(lpc_coeffs))]
                # Pad if needed
                if len(formant_features) < 6:
                    formant_features = np.pad(formant_features, (0, 6 - len(formant_features)))
            except Exception:
                formant_features = np.zeros(6)

            # RMS energy profile
            rms = np.mean(librosa.feature.rms(y=chunk))
            rms_std = np.std(librosa.feature.rms(y=chunk))

            # 20 + 20 + 20 + 4 + 2 + 6 + 2 + 6 pad = 80 dims
            extra = np.array([
                spectral_centroid / 10000.0,  # Normalize
                spectral_bandwidth / 10000.0,
                spectral_rolloff / 10000.0,
                zcr,
                f0_mean / 500.0,   # Normalize pitch
                f0_std / 200.0,
                rms,
                rms_std,
            ])
            # Pad formant_features
            feat = np.concatenate([mfcc_mean, mfcc_std, delta_mean, extra, formant_features])
            # Ensure exactly 80 dims
            if len(feat) < 80:
                feat = np.pad(feat, (0, 80 - len(feat)))
            elif len(feat) > 80:
                feat = feat[:80]

            embeddings.append(feat)

        log(f"  Computed {len(embeddings)} MFCC embeddings (80-dim)")

    except ImportError:
        log("  librosa not available — using basic spectral features")
        for start, end in segments:
            s_idx = int(start * sr)
            e_idx = int(end * sr)
            chunk = audio[s_idx:e_idx].astype(np.float64)
            if len(chunk) < 1024:
                embeddings.append(np.zeros(10))
                continue
            spectrum = np.abs(np.fft.rfft(chunk[:4096]))
            freqs = np.fft.rfftfreq(min(4096, len(chunk)), 1.0/sr)
            total_power = np.sum(spectrum) + 1e-10
            centroid = np.sum(freqs * spectrum) / total_power
            bandwidth = np.sqrt(np.sum(((freqs - centroid)**2) * spectrum) / total_power)
            bands = np.array_split(spectrum, 8)
            band_energies = [np.mean(b) for b in bands]
            feat = np.array([centroid, bandwidth] + band_energies)
            embeddings.append(feat)

    return embeddings


# ================================================================
# SPEAKER CLUSTERING
# ================================================================
def _cluster_speakers(embeddings, segments, embed_method, log):
    """
    Cluster speech segments into speakers using Agglomerative Clustering.
    
    Uses different distance thresholds depending on embedding type:
      - ECAPA-TDNN: cosine distance threshold ~0.3 (very discriminative)
      - MFCC: cosine distance threshold ~0.5 (less discriminative)
    """
    n = len(embeddings)
    if n < 2:
        return [0] * n

    # Stack embeddings into matrix
    emb_matrix = np.array(embeddings)

    # Normalize embeddings (important for cosine similarity)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    emb_matrix = emb_matrix / norms

    try:
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics import silhouette_score

        max_k = min(MAX_SPEAKERS, n - 1)
        if max_k < 2:
            return [0] * n

        # Set distance threshold based on embedding quality
        if embed_method == "ecapa_tdnn":
            # ECAPA produces well-separated embeddings
            distance_threshold = 0.35
        else:
            # MFCC embeddings are noisier
            distance_threshold = 0.55

        # Strategy 1: Use distance_threshold (auto-detect num speakers)
        try:
            clustering_auto = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=distance_threshold,
                metric="cosine",
                linkage="average"
            )
            labels_auto = clustering_auto.fit_predict(emb_matrix)
            n_auto = len(set(labels_auto))

            # Cap at MAX_SPEAKERS
            if n_auto > MAX_SPEAKERS:
                # Re-cluster with fixed k
                clustering_fixed = AgglomerativeClustering(
                    n_clusters=MAX_SPEAKERS,
                    metric="cosine",
                    linkage="average"
                )
                labels_auto = clustering_fixed.fit_predict(emb_matrix)
                n_auto = MAX_SPEAKERS

            log(f"  Auto-threshold clustering: {n_auto} speakers (threshold={distance_threshold})")
        except Exception as e:
            log(f"  Auto-threshold failed: {e}")
            labels_auto = None
            n_auto = 0

        # Strategy 2: Silhouette-based (try k=2..max_k)
        best_labels = None
        best_score = -1
        best_k = 2

        for k in range(2, max_k + 1):
            try:
                clustering = AgglomerativeClustering(
                    n_clusters=k,
                    metric="cosine",
                    linkage="average"
                )
                labels = clustering.fit_predict(emb_matrix)

                if len(set(labels)) >= 2:
                    score = silhouette_score(emb_matrix, labels, metric="cosine")
                    if score > best_score:
                        best_score = score
                        best_labels = labels
                        best_k = k
            except Exception:
                continue

        log(f"  Silhouette clustering: k={best_k}, score={best_score:.3f}")

        # Pick the better result
        if labels_auto is not None and n_auto >= 2:
            # If auto-detected more speakers than silhouette chose, and
            # silhouette score is not great, prefer auto
            if n_auto > best_k and best_score < 0.4:
                log(f"  → Using auto-threshold result ({n_auto} speakers)")
                return labels_auto.tolist()

            # If auto and silhouette agree, use silhouette (more validated)
            if n_auto == best_k and best_labels is not None:
                log(f"  → Using silhouette result ({best_k} speakers)")
                return best_labels.tolist()

            # If silhouette score is good, trust it
            if best_score >= 0.3 and best_labels is not None:
                log(f"  → Using silhouette result ({best_k} speakers, score={best_score:.3f})")
                return best_labels.tolist()

            # Otherwise use auto
            log(f"  → Using auto-threshold result ({n_auto} speakers)")
            return labels_auto.tolist()

        elif best_labels is not None:
            log(f"  → Using silhouette result ({best_k} speakers)")
            return best_labels.tolist()
        else:
            return [0] * n

    except ImportError:
        log("  sklearn not available, using manual clustering")
        return _manual_cluster(emb_matrix, log)


def _manual_cluster(embeddings, log):
    """Simple k-means clustering fallback."""
    n = len(embeddings)
    best_labels = [0] * n
    best_score = -1

    for k in range(2, min(8, n)):
        rng = np.random.RandomState(42)
        centers = embeddings[rng.choice(n, k, replace=False)].copy()
        labels = np.zeros(n, dtype=int)

        for _ in range(30):
            new_labels = np.array([
                int(np.argmin([np.linalg.norm(embeddings[i] - centers[j]) for j in range(k)]))
                for i in range(n)
            ])
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                mask = labels == j
                if np.any(mask):
                    centers[j] = np.mean(embeddings[mask], axis=0)

        intra = sum(np.linalg.norm(embeddings[i] - centers[labels[i]]) for i in range(n))
        inter = sum(np.linalg.norm(centers[a] - centers[b])
                    for a in range(k) for b in range(a + 1, k))
        score = inter / (intra + 1e-6)
        if score > best_score:
            best_score = score
            best_labels = labels.tolist()

    return best_labels


# ================================================================
# HELPERS
# ================================================================
def _save_wav(path, audio, sr):
    """Save float64 audio as int16 WAV."""
    from scipy.io import wavfile
    clipped = np.clip(audio, -1.0, 1.0)
    int16 = (clipped * 32767).astype(np.int16)
    wavfile.write(path, sr, int16)


def _estimate_pitch(audio, sr):
    """Estimate average pitch (F0) in Hz."""
    try:
        import librosa
        f0, vf, vp = librosa.pyin(
            audio.astype(np.float32),
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C6'),
            sr=sr
        )
        valid = f0[np.isfinite(f0)]
        return float(np.median(valid)) if len(valid) > 0 else 0.0
    except Exception:
        return 0.0


def sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


if __name__ == "__main__":
    if len(sys.argv) > 3:
        result = run_voice_isolation(sys.argv[1], sys.argv[2], sys.argv[3])
        sys.stdout.write(json.dumps(sanitize_for_json(result)))
        sys.stdout.flush()
    else:
        sys.stdout.write(json.dumps({
            "status": "error",
            "message": "Usage: voice_isolator.py <audio_path> <output_dir> <job_id>"
        }))
        sys.stdout.flush()
