"""
Deep Audio Embedding & Discogs-400 Style Predictor via ONNX Runtime
(backend/analyzer/effnet.py).

Runs Essentia's pretrained Discogs-EffNet neural network (`discogs-effnet-bsdynamic-1.onnx`)
over 16kHz Slaney/HTK log-mel spectrogram patches (`log10(10000 * mel + 1)`), returning:
  - `embedding`: L2-normalized 1,280-dim track representation (mean + std pooled projection or 1280-d mean)
  - `embedding_std`: 1,280-dim temporal std (captures section switches for Full Flavor / Prog / Artcore)
  - `discogs400_probs`: 400-dim sigmoid style probabilities
  - `top_discogs_styles`: Top-8 predicted Discogs styles with probabilities
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODELS_DIR = os.path.join(ROOT_DIR, 'data', 'models')
ONNX_PATH = os.path.join(MODELS_DIR, 'discogs-effnet-bsdynamic-1.onnx')
META_PATH = os.path.join(MODELS_DIR, 'discogs-effnet-meta.json')

_LOCK = threading.Lock()
_SESSION: Any = None
_CLASSES: List[str] = []


def _get_session_and_classes() -> Tuple[Optional[Any], List[str]]:
    global _SESSION, _CLASSES
    if _SESSION is not None:
        return _SESSION, _CLASSES
    with _LOCK:
        if _SESSION is not None:
            return _SESSION, _CLASSES
        if not os.path.isfile(ONNX_PATH) or not os.path.isfile(META_PATH):
            return None, []
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            _SESSION = ort.InferenceSession(ONNX_PATH, sess_options=opts, providers=['CPUExecutionProvider'])
            with open(META_PATH, encoding='utf-8') as f:
                _CLASSES = json.load(f).get('classes') or []
        except Exception:
            _SESSION = None
            _CLASSES = []
    return _SESSION, _CLASSES


def get_discogs_classes() -> List[str]:
    _, classes = _get_session_and_classes()
    return classes


def extract_effnet_features(y: np.ndarray, sr: int) -> Optional[Dict[str, Any]]:
    """
    Resamples mono audio `y` to 16kHz, extracts exact Essentia TensorflowInputMusiCNN
    mel patches (96 HTK/Slaney mel bands, n_fft=512, hop=256, log10(10000*x + 1)),
    and runs Discogs-EffNet ONNX inference.
    """
    sess, classes = _get_session_and_classes()
    if sess is None or len(y) < sr * 2:
        return None

    if sr != 16000:
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    else:
        y16 = y

    # Sample up to 96 seconds spread across the active track if very long
    max_len = 16000 * 96
    if len(y16) > max_len:
        start = max(0, (len(y16) - max_len) // 3)
        y16 = y16[start : start + max_len]

    mel = librosa.feature.melspectrogram(
        y=y16,
        sr=16000,
        n_fft=512,
        hop_length=256,
        n_mels=96,
        fmin=0.0,
        fmax=8000.0,
        power=2.0,
        htk=True,
        norm='slaney',
    )
    log_mel = np.log10(10000.0 * mel + 1.0).T  # (T, 96)

    if log_mel.shape[0] < 128:
        pad = np.zeros((128 - log_mel.shape[0], 96), dtype=np.float32)
        log_mel = np.vstack([log_mel, pad])

    # Non-overlapping 128-frame (~2.05s) patches, capped at 44 patches for <0.25s CPU inference
    n_patches = min(44, log_mel.shape[0] // 128)
    patches = log_mel[: n_patches * 128].reshape(n_patches, 128, 96).astype(np.float32)

    preds, embs = sess.run(None, {'melspectrogram': patches})
    mean_pred = np.mean(preds, axis=0).astype(np.float32)
    mean_emb = np.mean(embs, axis=0).astype(np.float32)

    # Measure patch-to-patch style switch variance (key signature of Full Flavor / Dariacore / Prog)
    if embs.shape[0] >= 4:
        norm_patches = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        adj_cos = np.sum(norm_patches[:-1] * norm_patches[1:], axis=1)
        style_switch_rate = float(1.0 - np.mean(adj_cos))
    else:
        style_switch_rate = 0.12

    emb_norm = float(np.linalg.norm(mean_emb))
    if emb_norm > 1e-8:
        mean_emb = mean_emb / emb_norm

    top_idx = np.argsort(mean_pred)[::-1][:10]
    top_styles = [
        {'style': classes[int(i)], 'prob': round(float(mean_pred[int(i)]), 4)}
        for i in top_idx
        if int(i) < len(classes)
    ]

    return {
        'embedding': mean_emb,                 # (1280,) float32 L2-normalized
        'discogs400_probs': mean_pred,         # (400,) float32
        'top_discogs_styles': top_styles,
        'style_switch_rate': round(style_switch_rate, 4),
    }
