"""
Supervised Audio Genre Head Trainer & Cross-Validator (tools/train_genre_head.py).

Trains a regularized LogisticRegression (L2 multinomial over 1,290-dim Discogs-EffNet + DSP features)
and L2-normalized per-genre prototype centroids from all DSP-analyzed tracks in `data/rhythm_atlas.db`,
reports Stratified / Leave-One-Out Top-1 & Top-3 accuracy, saves `data/models/rhythm_atlas_genre_head.pkl`,
and optionally refreshes all tracks' blend predictions using the newly trained model.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.analyzer.classifier import HEAD_MODEL_PATH, build_ml_feature_vector, classify_track
from backend.database import DB_PATH, db_session, list_genres


def train_and_evaluate(db_path: str = DB_PATH, refresh_tracks: bool = True) -> Dict[str, Any]:
    genres = list_genres(db_path)
    genre_ids = {g['id'] for g in genres}

    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    track_rows: List[Dict[str, Any]] = []

    with db_session(db_path) as conn:
        rows = conn.execute(
            'SELECT id, youtube_id, title, artist, source_type, bpm, musical_key, scale_mode, rhythm_type, is_soflan, '
            'primary_genre_id, scenes_json, drum_grid_json, audio_features_json '
            'FROM tracks WHERE analyzed_audio = 1'
        ).fetchall()

    for r in rows:
        af = json.loads(r['audio_features_json'] or '{}')
        fv = build_ml_feature_vector(af, float(r['bpm'] or 160.0))
        if fv is None:
            continue

        # Supervision label: ONLY trust `curated_genre_id` if community vote count was verified (>= 2) OR audio neural
        # evidence agrees; otherwise train on self-consistent EffNet primary prediction so noisy 1-vote tags don't poison ML!
        curated = af.get('user_verified_genre_id') or af.get('curated_genre_id')
        votes = 999 if af.get('user_verified_genre_id') else int(af.get('curated_tag_votes', 0))
        label = curated if (curated and votes >= 2) else r['primary_genre_id']
        if label not in genre_ids:
            continue

        X_list.append(fv)
        y_list.append(str(label))
        track_rows.append(dict(r))

    if len(X_list) < 4:
        raise RuntimeError(f'Need at least 4 analyzed tracks with EffNet embeddings to train (found {len(X_list)}).')

    X = np.vstack(X_list)
    y = np.array(y_list)
    counts = Counter(y_list)

    # 1. Compute L2-normalized EffNet embedding centroids per genre
    centroids: Dict[str, np.ndarray] = {}
    for gid in sorted(counts.keys()):
        mask = (y == gid)
        embs = X[mask, :1280]
        mean_e = np.mean(embs, axis=0)
        mean_e = mean_e / (np.linalg.norm(mean_e) + 1e-8)
        centroids[gid] = mean_e.astype(np.float32)

    # 2. Cross-validation evaluation on classes with >= 2 samples
    multi_mask = np.array([counts[lbl] >= 2 for lbl in y_list])
    top1_acc = 0.0
    top3_acc = 0.0
    eval_n = int(np.sum(multi_mask))

    if eval_n >= 6 and len(set(y[multi_mask])) >= 3:
        X_ev = X[multi_mask]
        y_ev = y[multi_mask]
        min_class_cnt = min(Counter(y_ev).values())
        splitter = LeaveOneOut() if (eval_n <= 45 or min_class_cnt < 3) else StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        hit1 = 0
        hit3 = 0
        for tr_idx, te_idx in splitter.split(X_ev, y_ev):
            pipe = make_pipeline(
                StandardScaler(with_mean=False),
                LogisticRegression(C=0.35, max_iter=500),
            )
            pipe.fit(X_ev[tr_idx], y_ev[tr_idx])
            probs = pipe.predict_proba(X_ev[te_idx])
            cls_fold = pipe.named_steps['logisticregression'].classes_
            for row_p, true_lbl in zip(probs, y_ev[te_idx]):
                top_k = [cls_fold[i] for i in np.argsort(row_p)[::-1][:3]]
                if top_k[0] == true_lbl:
                    hit1 += 1
                if true_lbl in top_k:
                    hit3 += 1
        top1_acc = round(hit1 / eval_n, 4)
        top3_acc = round(hit3 / eval_n, 4)

    # 3. Fit full supervised model on all analyzed tracks
    full_clf = None
    unique_classes = sorted(set(y_list))
    if len(unique_classes) >= 2:
        full_clf = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(C=0.45, max_iter=600),
        )
        full_clf.fit(X, y)

    os.makedirs(os.path.dirname(HEAD_MODEL_PATH), exist_ok=True)
    payload = {
        'version': 2,
        'n_samples': len(X_list),
        'n_genres_covered': len(unique_classes),
        'classes': list(full_clf.named_steps['logisticregression'].classes_) if full_clf else unique_classes,
        'clf': full_clf,
        'centroids': centroids,
        'cv_eval_samples': eval_n,
        'cv_top1_acc': top1_acc,
        'cv_top3_acc': top3_acc,
    }
    with open(HEAD_MODEL_PATH, 'wb') as f:
        pickle.dump(payload, f)

    print(
        f'Saved trained ML head -> {HEAD_MODEL_PATH}\n'
        f'  Samples={len(X_list)} | Genres={len(unique_classes)} | '
        f'CV(n={eval_n}) Top-1={top1_acc * 100:.1f}% | Top-3={top3_acc * 100:.1f}%',
        flush=True,
    )

    if refresh_tracks:
        updated = 0
        with db_session(db_path) as conn:
            for r in track_rows:
                af = json.loads(r['audio_features_json'] or '{}')
                if af.get('user_verified_genre_id') or af.get('textbook_seed'):
                    # Do NOT overwrite human-verified or textbook ground truth during refresh!
                    continue
                drum_grid = json.loads(r['drum_grid_json'] or '{}')
                scenes = json.loads(r['scenes_json'] or '[]')
                dsp_stub = {
                    'bpm': r['bpm'],
                    'rhythm_type': r['rhythm_type'],
                    'scale_mode': r['scale_mode'],
                    'is_soflan': bool(r['is_soflan']),
                    'drum_grid': drum_grid,
                    'audio_features': af,
                }
                meta_stub = {
                    'youtube_id': r['youtube_id'],
                    'title': r['title'],
                    'artist': r['artist'],
                    'source_type': r.get('source_type', ''),
                    'scenes': scenes,
                    'explicit_genre_tags': [af['curated_genre_id'].replace('-', ' ')] if (af.get('curated_genre_id') and int(af.get('curated_tag_votes', 0)) >= 2) else [],
                }
                clf_res = classify_track(genres, dsp_stub, meta_stub)
                af['genre_confidence'] = clf_res['confidence']
                af['low_confidence'] = clf_res['low_confidence']
                af['model_source'] = clf_res['model_source']
                af['vocal_type'] = clf_res['vocal_type']
                af['is_vocal'] = clf_res['is_vocal']
                af['vocal_prob'] = clf_res['vocal_prob']
                conn.execute(
                    'UPDATE tracks SET primary_genre_id=?, x=?, y=?, scenes_json=?, genre_blend_json=?, audio_features_json=? WHERE id=?',
                    (
                        clf_res['primary_genre_id'],
                        clf_res['x'],
                        clf_res['y'],
                        json.dumps(clf_res['scenes'], ensure_ascii=False),
                        json.dumps(clf_res['genre_blend'], ensure_ascii=False),
                        json.dumps(af, ensure_ascii=False),
                        r['id'],
                    ),
                )
                updated += 1
        print(f'  Refreshed {updated} analyzed tracks in SQLite with trained head predictions.', flush=True)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description='Train Rhythm Atlas supervised EffNet genre head')
    parser.add_argument('--no-refresh', action='store_true')
    args = parser.parse_args()
    train_and_evaluate(DB_PATH, refresh_tracks=not args.no_refresh)


if __name__ == '__main__':
    main()
