"""Acoustic feature extraction for motor speech screening.

Every feature describes HOW the voice is produced (timing, pitch, loudness,
voice quality, articulation), not WHAT is said, so the same features work
across languages and speaking tasks.
"""
import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call

SR = 16000

# Order matters: models and saved scalers rely on it.
FEATURE_GROUPS = {
    "rhythm": ["duration_s", "speech_rate", "pause_ratio", "pause_rate", "voiced_frac"],
    "pitch": ["f0_std_st", "f0_range_st"],
    "loudness": ["intensity_std_db", "shimmer_local"],
    "voice_quality": ["jitter_local", "hnr_db"],
    "articulation": ["f1_mean", "f2_mean", "f1_std", "f2_std",
                     "spec_centroid", "spec_flatness", "zcr"]
                    + [f"mfcc{i}_mean" for i in range(1, 14)]
                    + [f"mfcc{i}_std" for i in range(1, 14)],
}
FEATURE_NAMES = [f for g in FEATURE_GROUPS.values() for f in g]


def load_audio(path_or_array, sr=None):
    """Load to 16 kHz mono, trim leading/trailing silence, peak-normalise."""
    if isinstance(path_or_array, (str, bytes)) or hasattr(path_or_array, "__fspath__"):
        y, _ = librosa.load(path_or_array, sr=SR, mono=True)
    else:
        y = np.asarray(path_or_array, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1) if y.shape[1] < y.shape[0] else y.mean(axis=0)
        if sr is not None and sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    if y.size == 0:
        return y
    y = y - np.mean(y)
    yt, _ = librosa.effects.trim(y, top_db=30)
    if yt.size > 0:
        y = yt
    peak = np.max(np.abs(y)) if y.size else 0
    if peak > 0:
        y = 0.95 * y / peak
    return y.astype(np.float32)


def _timing(y):
    """Energy-based voice activity: speaking rate, pauses."""
    hop, win = int(0.010 * SR), int(0.025 * SR)
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop)[0]
    if rms.size == 0:
        return dict(speech_rate=np.nan, pause_ratio=np.nan, pause_rate=np.nan)
    thr = max(0.1 * np.percentile(rms, 95), 1e-4)
    active = rms > thr
    dur = len(y) / SR
    # pauses = silent runs of >= 150 ms inside the utterance
    min_run = int(0.150 / 0.010)
    pauses, run, pause_frames = 0, 0, 0
    for a in active:
        if not a:
            run += 1
        else:
            if run >= min_run:
                pauses += 1
                pause_frames += run
            run = 0
    pause_ratio = pause_frames * 0.010 / dur if dur > 0 else np.nan
    speech_time = max(active.sum() * 0.010, 1e-3)
    onsets = librosa.onset.onset_detect(y=y, sr=SR, hop_length=hop, units="time")
    return dict(speech_rate=len(onsets) / speech_time,  # syllable-like events per second of speech
                pause_ratio=pause_ratio,
                pause_rate=pauses / dur if dur > 0 else np.nan)


def _praat(y):
    out = dict(voiced_frac=np.nan, f0_std_st=np.nan, f0_range_st=np.nan,
               intensity_std_db=np.nan, jitter_local=np.nan, shimmer_local=np.nan,
               hnr_db=np.nan, f1_mean=np.nan, f2_mean=np.nan, f1_std=np.nan, f2_std=np.nan)
    if len(y) < int(0.1 * SR):
        return out
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    out["voiced_frac"] = float(voiced.mean()) if f0.size else np.nan
    if voiced.sum() >= 5:
        st = 12 * np.log2(f0[voiced] / 100.0)  # semitones: removes most male/female offset
        out["f0_std_st"] = float(np.std(st))
        out["f0_range_st"] = float(np.percentile(st, 95) - np.percentile(st, 5))
    try:
        inten = snd.to_intensity(minimum_pitch=75)
        vals = inten.values[0]
        vals = vals[vals > np.percentile(vals, 20)]
        out["intensity_std_db"] = float(np.std(vals)) if vals.size else np.nan
    except Exception:
        pass
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
        out["jitter_local"] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer_local"] = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except Exception:
        pass
    try:
        harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75)
        h = harm.values[0]
        h = h[h > -200]
        out["hnr_db"] = float(np.mean(h)) if h.size else np.nan
    except Exception:
        pass
    try:
        fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
        times = pitch.xs()[voiced]
        f1 = np.array([fm.get_value_at_time(1, t) for t in times])
        f2 = np.array([fm.get_value_at_time(2, t) for t in times])
        f1, f2 = f1[np.isfinite(f1)], f2[np.isfinite(f2)]
        if f1.size >= 5 and f2.size >= 5:
            out.update(f1_mean=float(np.mean(f1)), f2_mean=float(np.mean(f2)),
                       f1_std=float(np.std(f1)), f2_std=float(np.std(f2)))
    except Exception:
        pass
    for k in ("jitter_local", "shimmer_local"):
        if out[k] is not None and not np.isfinite(out[k]):
            out[k] = np.nan
    return out


def _spectral(y):
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=14, n_fft=512, hop_length=160)[1:]  # drop c0 (loudness)
    out = {f"mfcc{i+1}_mean": float(mf[i].mean()) for i in range(13)}
    out.update({f"mfcc{i+1}_std": float(mf[i].std()) for i in range(13)})
    out["spec_centroid"] = float(librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=512, hop_length=160).mean())
    out["spec_flatness"] = float(librosa.feature.spectral_flatness(y=y, n_fft=512, hop_length=160).mean())
    out["zcr"] = float(librosa.feature.zero_crossing_rate(y, frame_length=512, hop_length=160).mean())
    return out


def extract_features(path_or_array, sr=None):
    """Return a dict with every name in FEATURE_NAMES (NaN where undefined)."""
    y = load_audio(path_or_array, sr)
    feats = {k: np.nan for k in FEATURE_NAMES}
    if y.size < int(0.3 * SR):
        return feats
    feats["duration_s"] = len(y) / SR
    feats.update(_timing(y))
    feats.update(_praat(y))
    feats.update(_spectral(y))
    return {k: feats.get(k, np.nan) for k in FEATURE_NAMES}
