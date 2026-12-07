"""
Rhythm-Game & Doujin Music DSP + Deep Audio Feature Extractor (backend/analyzer/dsp.py).

Extracts:
1. Octave-corrected high-BPM tempo & Soflan (BPM fluctuation) metrics
2. Multi-band 16-step drum/bass grid & canonical rhythm-pattern classification
3. Bass-root + Mid-harmony split chroma, Viterbi diatonic HMM chord decoding
   (half-bar 2-beat resolution + 7th/sus4/dim/aug + slash bass inversion chords),
   Roman-numeral degree sequence, and named progression detection
4. Pretrained Discogs-EffNet ONNX 1,280-dim audio embeddings & 400-style probabilities
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

_CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', '.numba_cache'))
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR', _CACHE_DIR)

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from .effnet import extract_effnet_features

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Scale interval profiles (12 semitones from root)
SCALE_PROFILES: Dict[str, np.ndarray] = {
    'Major':             np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]),
    'Natural Minor':     np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    'Harmonic Minor':    np.array([6.33, 2.50, 3.52, 5.38, 2.50, 3.53, 2.50, 4.90, 4.15, 2.40, 2.10, 4.65]),
    'Phrygian Dominant': np.array([6.20, 4.70, 2.20, 2.30, 4.60, 3.80, 2.40, 4.90, 4.00, 2.30, 3.50, 2.20]),
    'Dorian':            np.array([6.20, 2.30, 3.70, 5.10, 2.50, 3.60, 2.50, 4.80, 2.40, 4.20, 3.60, 2.40]),
}

SCALE_DEGREES: Dict[str, List[int]] = {
    'Major':             [0, 2, 4, 5, 7, 9, 11],
    'Natural Minor':     [0, 2, 3, 5, 7, 8, 10],
    'Harmonic Minor':    [0, 2, 3, 5, 7, 8, 11],
    'Phrygian Dominant': [0, 1, 4, 5, 7, 8, 10],
    'Dorian':            [0, 2, 3, 5, 7, 9, 10],
}

ROMAN_MAJOR = ['I', 'bII', 'ii', 'bIII', 'iii', 'IV', '#IV', 'V', 'bVI', 'vi', 'bVII', 'vii°']
ROMAN_MINOR = ['i', 'bII', 'ii°', 'III', 'III+', 'iv', '#iv°', 'v', 'bVI', 'vi', 'bVII', 'vii°']

# Expanded chord templates with anti-hallucination complexity penalty:
# (suffix, intervals[(semitone, weight)], complexity_penalty, is_minor_like)
CHORD_QUALITIES: List[Tuple[str, List[Tuple[int, float]], float, bool]] = [
    ('',     [(0, 1.00), (4, 0.88), (7, 0.92)],                         0.00, False),
    ('m',    [(0, 1.00), (3, 0.90), (7, 0.92)],                         0.00, True),
    ('7',    [(0, 1.00), (4, 0.82), (7, 0.80), (10, 0.76)],             0.045, False),
    ('maj7', [(0, 1.00), (4, 0.82), (7, 0.80), (11, 0.76)],             0.052, False),
    ('m7',   [(0, 1.00), (3, 0.84), (7, 0.80), (10, 0.76)],             0.042, True),
    ('sus4', [(0, 1.00), (5, 0.90), (7, 0.88)],                         0.055, False),
    ('dim',  [(0, 1.00), (3, 0.88), (6, 0.88)],                         0.075, True),
    ('aug',  [(0, 1.00), (4, 0.88), (8, 0.88)],                         0.085, False),
]


def _build_chord_bank() -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, List[List[int]]]:
    names: List[str] = []
    mats: List[np.ndarray] = []
    roots: List[int] = []
    penalties: List[float] = []
    pitch_sets: List[List[int]] = []

    for root in range(12):
        for suffix, intervals, pen, _ in CHORD_QUALITIES:
            vec = np.zeros(12, dtype=np.float32)
            pset: List[int] = []
            for semi, weight in intervals:
                pc = (root + semi) % 12
                vec[pc] = weight
                pset.append(pc)
            vec /= np.linalg.norm(vec) + 1e-8
            names.append(f'{NOTE_NAMES[root]}{suffix}')
            mats.append(vec)
            roots.append(root)
            penalties.append(pen)
            pitch_sets.append(pset)

    return (
        names,
        np.vstack(mats),
        np.array(roots, dtype=np.int32),
        np.array(penalties, dtype=np.float32),
        pitch_sets,
    )


CHORD_NAMES, CHORD_MATRIX, CHORD_ROOTS, CHORD_PENALTIES, CHORD_PITCH_SETS = _build_chord_bank()


def chord_to_roman_token(chord_label: str, key_root: int, scale_mode: str) -> str:
    """Converts a chord symbol like 'Fmaj7' or 'G/B' into a normalized Roman degree token (e.g. 'IVmaj7', 'V')."""
    base = chord_label.split('/')[0].strip()
    if not base:
        return ''
    r_str = base[:2] if len(base) >= 2 and base[1] == '#' else base[:1]
    if r_str not in NOTE_NAMES:
        return base
    qual = base[len(r_str):]
    deg = (NOTE_NAMES.index(r_str) - key_root) % 12
    is_minor_key = 'Minor' in scale_mode or scale_mode in ('Dorian', 'Phrygian Dominant')

    table = ROMAN_MINOR if is_minor_key else ROMAN_MAJOR
    rom = table[deg]
    # Adjust case to actual chord quality
    if qual.startswith('m') and not qual.startswith('maj'):
        rom = rom.lower().replace('°', '').replace('+', '')
        suf = qual[1:]  # e.g. '7' from 'm7'
    elif qual.startswith('dim'):
        rom = rom.lower().replace('°', '') + '°'
        suf = ''
    else:
        # Major / dominant / maj7 / sus4
        if rom[0] == 'b' or rom[0] == '#':
            rom = rom[0] + rom[1:].upper().replace('°', '').replace('+', '')
        else:
            rom = rom.upper().replace('°', '').replace('+', '')
        suf = qual
    return f'{rom}{suf}'


def detect_named_progressions_from_degrees(deg_seq: List[int], scale_mode: str) -> Tuple[List[str], str]:
    """
    Scans deduplicated root-degree sequence (0..11 relative to tonic) for signature
    Japanese / Doujin / Rhythm-Game progressions. Returns (tags, summary_str).
    """
    if not deg_seq:
        return [], ''

    # Normalize relative minor <-> relative major perspectives so Royal Road / Marusa
    # work whether the track was estimated in C Major or A Natural Minor!
    is_min = 'Minor' in scale_mode or scale_mode == 'Dorian'
    major_rel = [(d - 3) % 12 for d in deg_seq] if is_min else list(deg_seq)
    minor_rel = [(d + 3) % 12 for d in deg_seq] if not is_min else list(deg_seq)

    s_maj = '-' + '-'.join(str(d) for d in major_rel) + '-'
    s_min = '-' + '-'.join(str(d) for d in minor_rel) + '-'
    s_raw = '-' + '-'.join(str(d) for d in deg_seq) + '-'

    found: List[Tuple[str, str]] = []

    if any(p in s_maj for p in ('-5-7-4-9-', '-5-7-4-9', '-5-4-9-0-')):
        found.append(('royal_road', 'IV - V - iii - vi (왕도진행)'))
    if any(p in s_maj for p in ('-5-4-9-', '-5-3-4-9-')) and 'royal_road' not in [k for k, _ in found]:
        found.append(('marusa', 'IVmaj7 - III7 - vi7 (마루사 진행 / Just the Two of Us)'))
    if any(p in s_maj for p in ('-9-5-7-0-', '-5-7-9-0-')):
        found.append(('komuro', 'vi - IV - V - I (코무로·팝 업리프팅 진행)'))
    if any(p in s_min for p in ('-0-8-10-0-', '-8-10-0-', '-8-10-3-')):
        found.append(('aeolian_boss', 'i - bVI - bVII - i (애올리안 단조 진행)'))
    if any(p in s_min for p in ('-0-5-7-0-', '-5-7-0-')) and 'Harmonic' in scale_mode:
        found.append(('gothic_harmonic', 'i - iv - V7 - i (고딕 화성단조 진행)'))
    if any(p in s_raw for p in ('-0-1-0-', '-0-1-3-1-')):
        found.append(('phrygian_pedal', 'i - bII - i (프리지안 텐션 페달)'))
    if any(p in s_maj for p in ('-0-7-9-4-5-', '-0-7-9-5-')):
        found.append(('canon', 'I - V - vi - iii - IV (캐논 변주 진행)'))
    if any(p in s_maj for p in ('-2-7-0-', '-2-7-0-9-')):
        found.append(('jazz_251', 'ii7 - V7 - Imaj7 (투파이브원 재즈 진행)'))

    tags = [k for k, _ in found]
    summary = found[0][1] if found else ''
    return tags, summary


def _bandpass(y: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(0.001, min(0.98, low_hz / nyq))
    hi = max(lo + 0.01, min(0.99, high_hz / nyq))
    sos = butter(3, [lo, hi], btype='bandpass', output='sos')
    return sosfilt(sos, y)


def _trim_active_audio(y: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
    if len(y) < sr * 4:
        return y, 0.0
    yt, idx = librosa.effects.trim(y, top_db=34)
    if len(yt) < sr * 4:
        return y, 0.0
    return yt, float(idx[0]) / sr


def _estimate_rhythm_game_tempo(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
) -> Tuple[float, float, bool, np.ndarray, float, float]:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    raw_tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length, start_bpm=155.0, tightness=90
    )
    bpm = float(np.atleast_1d(raw_tempo)[0]) if raw_tempo is not None else 140.0
    if bpm <= 0 or np.isnan(bpm):
        bpm = 140.0

    y_hi = _bandpass(y, sr, 2500.0, 9000.0)
    hi_env = librosa.onset.onset_strength(y=y_hi, sr=sr, hop_length=hop_length)
    hi_peaks = librosa.util.peak_pick(hi_env, pre_max=2, post_max=2, pre_avg=4, post_avg=4, delta=0.35, wait=2)
    dur = max(1.0, len(y) / sr)
    onset_density = float(len(hi_peaks) / dur)

    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-8)
    peak = float(np.percentile(np.abs(y), 99.5) + 1e-8)
    crest_factor = float(peak / rms)

    if 78.0 <= bpm <= 114.0 and onset_density >= 5.2:
        bpm *= 2.0
    elif bpm < 78.0 and onset_density >= 3.5:
        bpm *= 2.0

    win_sec = 8.0
    step_sec = 4.0
    frames_per_sec = sr / hop_length
    win_f = int(win_sec * frames_per_sec)
    step_f = int(step_sec * frames_per_sec)
    local_bpms: List[float] = []
    if len(onset_env) > win_f * 2:
        for start_f in range(0, len(onset_env) - win_f, step_f):
            seg = onset_env[start_f : start_f + win_f]
            if float(np.mean(seg)) < 0.08:
                continue
            t_est = librosa.feature.tempo(onset_envelope=seg, sr=sr, hop_length=hop_length, start_bpm=bpm)
            lv = float(np.atleast_1d(t_est)[0])
            if abs(lv * 2.0 - bpm) < abs(lv - bpm) * 0.6:
                lv *= 2.0
            elif abs(lv * 0.5 - bpm) < abs(lv - bpm) * 0.6:
                lv *= 0.5
            local_bpms.append(lv)

    if len(local_bpms) >= 3:
        arr = np.array(local_bpms, dtype=np.float32)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        rel_spread = float((np.percentile(arr, 85) - np.percentile(arr, 15)) / max(med, 1.0))
        stability = float(np.clip(1.0 - (mad / max(med * 0.15, 1.0)), 0.1, 1.0))
        is_soflan = bool(rel_spread > 0.085 and mad > 4.5)
    else:
        stability = 0.95
        is_soflan = False

    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
    if len(beat_times) >= 2:
        tracked_bpm = 60.0 / float(np.median(np.diff(beat_times)))
        if bpm > tracked_bpm * 1.65:
            interp: List[float] = []
            for i in range(len(beat_times) - 1):
                interp.append(float(beat_times[i]))
                interp.append(0.5 * float(beat_times[i] + beat_times[i + 1]))
            interp.append(float(beat_times[-1]))
            beat_times = np.array(interp, dtype=np.float64)

    return round(bpm, 1), round(stability, 3), is_soflan, beat_times, round(onset_density, 2), round(crest_factor, 2)


def _extract_16step_drum_grid_and_rhythm_type(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    bpm: float,
    perc_ratio: float,
    sub_bass_ratio: float,
    crest_factor: float,
) -> Tuple[Dict[str, List[int]], str, Dict[str, float]]:
    hop = 256
    y_sub = _bandpass(y, sr, 30.0, 115.0)
    y_bass = _bandpass(y, sr, 85.0, 240.0)
    y_mid = _bandpass(y, sr, 250.0, 2400.0)
    y_hat = _bandpass(y, sr, 3500.0, 9500.0)

    env_kick = librosa.onset.onset_strength(y=y_sub, sr=sr, hop_length=hop)
    env_bass = np.abs(librosa.feature.rms(y=y_bass, frame_length=1024, hop_length=hop)[0])
    env_snare = librosa.onset.onset_strength(y=y_mid, sr=sr, hop_length=hop)
    env_hat = librosa.onset.onset_strength(y=y_hat, sr=sr, hop_length=hop)

    grid_acc = {
        'kick': np.zeros(16, dtype=np.float64),
        'snare': np.zeros(16, dtype=np.float64),
        'hat': np.zeros(16, dtype=np.float64),
        'bass': np.zeros(16, dtype=np.float64),
    }

    if len(beat_times) >= 8:
        n_bars = (len(beat_times) - 1) // 4
        for b in range(min(n_bars, 32)):
            t0 = beat_times[b * 4]
            t1 = beat_times[b * 4 + 4]
            if t1 <= t0:
                continue
            step_dt = (t1 - t0) / 16.0
            for s in range(16):
                ts_a = t0 + s * step_dt
                ts_b = ts_a + step_dt
                fa = max(0, int(ts_a * sr / hop))
                fb = max(fa + 1, int(ts_b * sr / hop))
                grid_acc['kick'][s] += float(np.max(env_kick[fa:min(fb, len(env_kick))])) if fa < len(env_kick) else 0.0
                grid_acc['snare'][s] += float(np.max(env_snare[fa:min(fb, len(env_snare))])) if fa < len(env_snare) else 0.0
                grid_acc['hat'][s] += float(np.max(env_hat[fa:min(fb, len(env_hat))])) if fa < len(env_hat) else 0.0
                grid_acc['bass'][s] += float(np.mean(env_bass[fa:min(fb, len(env_bass))])) if fa < len(env_bass) else 0.0

    norm_grid: Dict[str, np.ndarray] = {}
    binary_grid: Dict[str, List[int]] = {}
    thresh_map = {'kick': 0.56, 'snare': 0.58, 'hat': 0.52, 'bass': 0.58}
    for k, arr in grid_acc.items():
        mx = float(np.max(arr))
        mn = float(np.min(arr))
        scaled = (arr - mn) / (mx - mn + 1e-8) if mx > mn else np.zeros(16)
        norm_grid[k] = scaled
        binary_grid[k] = [1 if v >= thresh_map[k] else 0 for v in scaled]

    k_v = norm_grid['kick']
    s_v = norm_grid['snare']
    b_v = norm_grid['bass']

    four_score = float(np.mean(k_v[[0, 4, 8, 12]]) - 0.65 * np.mean(k_v[[2, 6, 10, 14]]))
    offbeat_bass = float(np.mean(b_v[[1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]]) - 0.5 * np.mean(b_v[[0, 4, 8, 12]]))
    rolling_16 = float(np.mean(b_v[[1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]]) - np.std(b_v[[1, 2, 3, 5, 6, 7]]))
    breakbeat_sync = float(np.mean(k_v[[0, 2, 10]]) + np.mean(s_v[[4, 7, 9, 12, 15]]) - 0.5 * k_v[4] - 0.5 * k_v[8])
    halftime_score = float(k_v[0] + s_v[8] - 0.5 * (k_v[4] + k_v[12]))
    triplet_bounce = float(np.mean(k_v[[0, 4, 8, 11, 14]]) - 0.4 * k_v[12])
    # Genuine Gabber/Frenchcore/Speedcore distorted kicks have heavy sustained sub-bass (>0.31) AND strict 4-on-floor kick dominance
    is_gabber_sub = (sub_bass_ratio > 0.31 and crest_factor < 4.1 and four_score > 0.32)
    dist_kick_score = float(four_score * 0.85 + (0.52 if is_gabber_sub else -0.15) + (0.20 if (bpm >= 188 and sub_bass_ratio > 0.28) else 0.0))
    rock_backbeat = float(0.65 * np.mean(s_v[[4, 12]]) + 0.25 * np.mean(s_v[[2, 6, 10, 14]]) + (0.38 if perc_ratio < 0.48 else 0.0))

    scores = {
        'four_on_floor': four_score + 0.25 * max(0.0, offbeat_bass),
        'distorted_kick': dist_kick_score,
        'rolling_16th': four_score + 0.45 * max(0.0, rolling_16),
        'breakbeat': breakbeat_sync * 0.75 + (0.2 if 162 <= bpm <= 215 else 0.0),
        'halftime_bass': halftime_score * 0.65 + (0.2 if 135 <= bpm <= 180 else 0.0),
        'triplet_bounce': triplet_bounce * 0.75,
        'syncopated_rock': rock_backbeat,
        'free_orchestral': float(0.85 if perc_ratio < 0.20 and bpm < 130 else 0.1),
    }
    best_rhythm = max(scores.items(), key=lambda kv: kv[1])[0]
    return binary_grid, best_rhythm, {k: round(v, 3) for k, v in scores.items()}


def _build_viterbi_transition_matrix(key_root: int, scale_mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs a music-theoretic transition bonus matrix (N_chords x N_chords)
    and diatonic prior vector (N_chords,) for Viterbi chord decoding.
    """
    n_c = len(CHORD_NAMES)
    scale_pcs = {(key_root + d) % 12 for d in SCALE_DEGREES.get(scale_mode, SCALE_DEGREES['Natural Minor'])}

    # Diatonic prior: reward chords whose constituent notes belong to the detected scale
    prior = np.zeros(n_c, dtype=np.float32)
    for idx, pset in enumerate(CHORD_PITCH_SETS):
        in_scale = sum(1 for pc in pset if pc in scale_pcs)
        prior[idx] = 0.055 * (in_scale / len(pset)) - CHORD_PENALTIES[idx]

    # Transition matrix T[prev, curr]
    trans = np.full((n_c, n_c), -0.04, dtype=np.float32)
    for i in range(n_c):
        r1 = int(CHORD_ROOTS[i])
        for j in range(n_c):
            r2 = int(CHORD_ROOTS[j])
            interval = (r2 - r1) % 12
            if i == j:
                trans[i, j] = 0.11   # smooth self-persistence across half-bars
            elif interval == 0:
                trans[i, j] = 0.04   # quality change on same root (e.g. sus4 -> maj)
            elif interval in (5, 7):
                trans[i, j] = 0.075  # circle of fifths / dominant -> tonic (V -> I, ii -> V)
            elif interval in (2, 10):
                trans[i, j] = 0.045  # whole-step motion (IV -> V, bVI -> bVII, bVII -> i)
            elif interval in (8, 9, 3, 4):
                trans[i, j] = 0.035  # relative mediant motion (I -> vi, iii -> vi, IV -> III7)

    return prior, trans


def _extract_harmony_and_chords(
    S_harm: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    time_offset: float,
) -> Tuple[str, str, int, List[Dict[str, Any]], str, List[str], float]:
    """
    Bass-root + Mid-harmony split chroma + Viterbi HMM chord transcription
    at half-bar (2-beat) resolution, with slash-chord inversion detection and merging.
    """
    n_fft = 4096
    hop = 512
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Isolate bass fundamentals (45..250 Hz) vs chordal mid-register (140..2800 Hz, excluding noisy soprano/hats)
    S_bass = S_harm.copy()
    S_bass[(freqs < 45.0) | (freqs > 250.0), :] = 0.0

    S_mid = S_harm.copy()
    S_mid[(freqs < 135.0) | (freqs > 2800.0), :] = 0.0

    # Log-compressed power chroma reduces melody harmonic dominance
    chroma_bass = librosa.feature.chroma_stft(S=np.log1p(15.0 * (S_bass ** 2)), sr=sr, n_fft=n_fft, hop_length=hop)
    chroma_mid = librosa.feature.chroma_stft(S=np.log1p(10.0 * (S_mid ** 2)), sr=sr, n_fft=n_fft, hop_length=hop)

    combined_chroma = 0.68 * chroma_mid + 0.32 * chroma_bass
    mean_chroma = np.mean(combined_chroma, axis=1)
    mean_chroma /= np.linalg.norm(mean_chroma) + 1e-8

    best_score = -1e9
    best_root = 0
    best_mode = 'Natural Minor'

    for root in range(12):
        for mode_name, prof in SCALE_PROFILES.items():
            rotated = np.roll(prof, root)
            rotated = rotated / (np.linalg.norm(rotated) + 1e-8)
            sc = float(np.dot(mean_chroma, rotated))
            if sc > best_score:
                best_score = sc
                best_root = root
                best_mode = mode_name

    key_str = f'{NOTE_NAMES[best_root]} {best_mode}'
    prior_vec, trans_mat = _build_viterbi_transition_matrix(best_root, best_mode)

    # Build half-bar (2-beat) segments for crisp J-Pop / Rhythm-Game harmonic rhythm
    step_beats = 2
    raw_segments: List[Dict[str, Any]] = []
    emissions: List[np.ndarray] = []
    bass_vectors: List[np.ndarray] = []

    if len(beat_times) >= 4:
        n_segs = min(340, (len(beat_times) - 1) // step_beats)
        for i in range(n_segs):
            b_start = float(beat_times[i * step_beats])
            b_end = float(beat_times[min(len(beat_times) - 1, (i + 1) * step_beats)])
            fa = max(0, int(b_start * sr / hop))
            fb = max(fa + 1, int(b_end * sr / hop))

            seg_mid = np.mean(chroma_mid[:, fa : min(fb, chroma_mid.shape[1])], axis=1)
            seg_bas = np.mean(chroma_bass[:, fa : min(fb, chroma_bass.shape[1])], axis=1)

            n_mid = float(np.linalg.norm(seg_mid))
            n_bas = float(np.linalg.norm(seg_bas))
            if n_mid < 1e-5 and n_bas < 1e-5:
                continue

            if n_mid > 1e-5:
                seg_mid = seg_mid / n_mid
            if n_bas > 1e-5:
                seg_bas = seg_bas / n_bas

            # Chord emission = mid-harmony template cosine + bass-root boost + diatonic prior
            chord_sim = CHORD_MATRIX @ seg_mid
            bass_root_boost = 0.24 * seg_bas[CHORD_ROOTS]
            em = chord_sim + bass_root_boost + prior_vec

            raw_segments.append({
                'half_idx': i,
                'bar': (i // 2) + 1,
                'beat': 1 if (i % 2 == 0) else 3,
                'time': round(b_start + time_offset, 2),
                'end': round(b_end + time_offset, 2),
            })
            emissions.append(em)
            bass_vectors.append(seg_bas)

    timeline: List[Dict[str, Any]] = []
    if emissions:
        em_mat = np.vstack(emissions)  # (T, N_chords)
        T_len, n_c = em_mat.shape
        dp = np.zeros((T_len, n_c), dtype=np.float32)
        back = np.zeros((T_len, n_c), dtype=np.int32)
        dp[0] = em_mat[0]

        for t in range(1, T_len):
            scores = dp[t - 1][:, None] + trans_mat  # (N_chords, N_chords)
            best_prev = np.argmax(scores, axis=0)
            dp[t] = em_mat[t] + scores[best_prev, np.arange(n_c)]
            back[t] = best_prev

        path = [int(np.argmax(dp[-1]))]
        for t in range(T_len - 1, 0, -1):
            path.append(int(back[t, path[-1]]))
        path.reverse()

        decoded_half_bars: List[Dict[str, Any]] = []
        for seg, c_idx, b_vec, em_vec in zip(raw_segments, path, bass_vectors, emissions):
            chord_name = CHORD_NAMES[c_idx]
            root_pc = int(CHORD_ROOTS[c_idx])
            pset = CHORD_PITCH_SETS[c_idx]

            # Slash chord (inversion) check: if bass strongly emphasizes a non-root chord tone (3rd or 5th or 7th)
            dom_bass_pc = int(np.argmax(b_vec))
            if (
                dom_bass_pc != root_pc
                and dom_bass_pc in pset
                and float(b_vec[dom_bass_pc]) >= 0.60
                and float(b_vec[dom_bass_pc]) > float(b_vec[root_pc]) * 1.42
            ):
                chord_name = f'{chord_name}/{NOTE_NAMES[dom_bass_pc]}'

            # Confidence from margin between best and median emission
            sorted_em = np.sort(em_vec)
            conf = float(np.clip((sorted_em[-1] - sorted_em[-8]) * 2.4, 0.25, 0.99))

            decoded_half_bars.append({
                'bar': seg['bar'],
                'beat': seg['beat'],
                'time': seg['time'],
                'end': seg['end'],
                'chord': chord_name,
                'roman': chord_to_roman_token(chord_name, best_root, best_mode),
                'conf': round(conf, 2),
            })

        # Merge two halves of the SAME bar if they share the exact same chord, keeping half-bars when a mid-bar change occurs!
        idx = 0
        while idx < len(decoded_half_bars):
            cur = decoded_half_bars[idx]
            if (
                idx + 1 < len(decoded_half_bars)
                and decoded_half_bars[idx + 1]['bar'] == cur['bar']
                and decoded_half_bars[idx + 1]['chord'] == cur['chord']
            ):
                nxt = decoded_half_bars[idx + 1]
                timeline.append({
                    'bar': cur['bar'],
                    'beat': 1,
                    'sub': '',
                    'time': cur['time'],
                    'end': nxt['end'],
                    'chord': cur['chord'],
                    'roman': cur['roman'],
                    'conf': round(0.5 * (cur['conf'] + nxt['conf']), 2),
                })
                idx += 2
            else:
                has_sibling_in_bar = (
                    (idx + 1 < len(decoded_half_bars) and decoded_half_bars[idx + 1]['bar'] == cur['bar'])
                    or (idx > 0 and decoded_half_bars[idx - 1]['bar'] == cur['bar'])
                )
                timeline.append({
                    'bar': cur['bar'],
                    'beat': cur['beat'],
                    'sub': ('.1' if cur['beat'] == 1 else '.3') if has_sibling_in_bar else '',
                    'time': cur['time'],
                    'end': cur['end'],
                    'chord': cur['chord'],
                    'roman': cur['roman'],
                    'conf': cur['conf'],
                })
                idx += 1

    # Extract root-degree sequence for named progression tagging & search
    chord_roots_deg: List[int] = []
    for item in timeline:
        base = item['chord'].split('/')[0]
        r_str = base[:2] if len(base) >= 2 and base[1] == '#' else base[:1]
        if r_str in NOTE_NAMES:
            deg = (NOTE_NAMES.index(r_str) - best_root) % 12
            if not chord_roots_deg or chord_roots_deg[-1] != deg:
                chord_roots_deg.append(deg)

    prog_tags, prog_summary = detect_named_progressions_from_degrees(chord_roots_deg[:48], best_mode)
    if not prog_summary and timeline:
        uniq_seq: List[str] = []
        for it in timeline:
            if not uniq_seq or uniq_seq[-1] != it['chord']:
                uniq_seq.append(it['chord'])
            if len(uniq_seq) >= 4:
                break
        prog_summary = ' - '.join(uniq_seq)

    chroma_diff = np.diff(combined_chroma, axis=1)
    harmonic_flux = float(np.mean(np.linalg.norm(chroma_diff, axis=0))) if chroma_diff.shape[1] > 0 else 0.0
    return key_str, best_mode, best_root, timeline, prog_summary, prog_tags, round(harmonic_flux, 3)


def analyze_wav_file(wav_path: str) -> Dict[str, Any]:
    """Full DSP + Pretrained EffNet ONNX pipeline over a mono WAV file."""
    y_full, sr = sf.read(wav_path, dtype='float32', always_2d=False)
    if y_full.ndim > 1:
        y_full = np.mean(y_full, axis=1)

    duration_sec = round(float(len(y_full) / sr), 2)
    y, offset_sec = _trim_active_audio(y_full, sr)

    max_samples = int(sr * 135)
    if len(y) > max_samples:
        y = y[:max_samples]

    # 4096-pt STFT gives ~5.4 Hz bin resolution at 22.05kHz for clean bass-note separation
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=512))
    S_harm, S_perc = librosa.decompose.hpss(S, margin=1.4)
    harm_energy = float(np.mean(S_harm ** 2) + 1e-9)
    perc_energy = float(np.mean(S_perc ** 2) + 1e-9)
    perc_ratio = float(perc_energy / (harm_energy + perc_energy))

    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    total_spec = float(np.sum(S) + 1e-9)
    sub_bass_ratio = float(np.sum(S[freqs <= 130.0, :]) / total_spec)
    high_bright_ratio = float(np.sum(S[freqs >= 4000.0, :]) / total_spec)

    # Vocal Formant & Singing Articulation Acoustic Sensor (320..3400 Hz harmonic focus + syllable modulation)
    formant_mask = (freqs >= 320.0) & (freqs <= 3400.0)
    total_harm = float(np.sum(S_harm) + 1e-9)
    formant_harm_ratio = float(np.sum(S_harm[formant_mask, :]) / total_harm)
    # Human/synth vocals articulate syllables around 2.5~6.5 Hz envelope modulation in the formant band
    formant_env = np.mean(S_harm[formant_mask, :], axis=0)
    if len(formant_env) > 32:
        f_norm = (formant_env - np.mean(formant_env)) / (np.std(formant_env) + 1e-8)
        env_spec = np.abs(np.fft.rfft(f_norm))
        env_freqs = np.fft.rfftfreq(len(f_norm), d=512.0 / sr)
        syl_band = (env_freqs >= 1.8) & (env_freqs <= 7.5)
        vocal_mod_ratio = float(np.sum(env_spec[syl_band]) / (np.sum(env_spec) + 1e-8))
    else:
        vocal_mod_ratio = 0.25
    centroid_hz = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=S)))

    bpm, stability, is_soflan, beat_times, onset_density, crest_factor = _estimate_rhythm_game_tempo(y, sr)

    drum_grid, rhythm_type, rhythm_scores = _extract_16step_drum_grid_and_rhythm_type(
        y, sr, beat_times, bpm, perc_ratio, sub_bass_ratio, crest_factor
    )

    musical_key, scale_mode, key_root, chords_timeline, prog_summary, prog_tags, harmonic_flux = _extract_harmony_and_chords(
        S_harm, sr, beat_times, offset_sec
    )

    # Pretrained Deep Audio Neural Network (Discogs-EffNet ONNX)
    effnet_res: Optional[Dict[str, Any]] = extract_effnet_features(y, sr)

    audio_features: Dict[str, Any] = {
        'perc_ratio': round(perc_ratio, 3),
        'sub_bass_ratio': round(sub_bass_ratio, 3),
        'high_bright_ratio': round(high_bright_ratio, 3),
        'formant_harm_ratio': round(formant_harm_ratio, 3),
        'vocal_mod_ratio': round(vocal_mod_ratio, 3),
        'centroid_hz': round(centroid_hz, 1),
        'flatness': round(flatness, 4),
        'onset_density': onset_density,
        'crest_factor': crest_factor,
        'harmonic_flux': harmonic_flux,
        'key_root': key_root,
        'progression_tags': prog_tags,
        'rhythm_scores': rhythm_scores,
    }
    if effnet_res is not None:
        audio_features['top_discogs_styles'] = effnet_res['top_discogs_styles']
        audio_features['style_switch_rate'] = effnet_res['style_switch_rate']
        # Store compact rounded 1280-d embedding & 400-d probabilities for instant ML retraining without re-downloading audio!
        audio_features['effnet_emb'] = [round(float(v), 4) for v in effnet_res['embedding']]
        audio_features['discogs400_top_idx'] = [
            [int(i), round(float(effnet_res['discogs400_probs'][i]), 4)]
            for i in np.argsort(effnet_res['discogs400_probs'])[::-1][:35]
        ]

    return {
        'duration_sec': duration_sec,
        'bpm': bpm,
        'bpm_stability': stability,
        'is_soflan': is_soflan,
        'musical_key': musical_key,
        'scale_mode': scale_mode,
        'rhythm_type': rhythm_type,
        'drum_grid': drum_grid,
        'progression_summary': prog_summary,
        'chords_timeline': chords_timeline,
        'audio_features': audio_features,
        '_effnet_raw': effnet_res,
    }
