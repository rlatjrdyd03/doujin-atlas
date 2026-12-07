"""
End-to-end YouTube -> Ephemeral WAV -> DSP -> Genre Classification -> SQLite Pipeline
(backend/pipeline.py).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from .analyzer.classifier import classify_track
from .analyzer.dsp import analyze_wav_file
from .analyzer.youtube import extract_youtube_id, fetch_ephemeral_youtube_wav
from .database import DB_PATH, db_session, get_track, get_track_by_youtube_id, list_genres, upsert_track

ProgressCallback = Callable[[str, int, str], None]


def analyze_and_store_youtube(
    url_or_id: str,
    db_path: str = DB_PATH,
    force_reanalyze: bool = False,
    extra_meta: Optional[Dict[str, Any]] = None,
    on_progress: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    def report(stage: str, pct: int, msg: str) -> None:
        if on_progress:
            on_progress(stage, pct, msg)

    vid = extract_youtube_id(url_or_id)
    prev_existing = get_track_by_youtube_id(vid, db_path=db_path) if vid else None
    if prev_existing and not force_reanalyze and prev_existing.get('analyzed_audio'):
        report('done', 100, '이미 오디오 정밀 분석이 완료된 트랙입니다.')
        return prev_existing

    curated_gid = None
    if prev_existing:
        # Preserve curated Open-DB supervision tag if previously imported from VocaDB/TouhouDB
        with db_session(db_path) as conn:
            row_af = conn.execute('SELECT audio_features_json, primary_genre_id, source_type FROM tracks WHERE id=?', (prev_existing['id'],)).fetchone()
            if row_af:
                import json as _json
                prev_af = _json.loads(row_af['audio_features_json'] or '{}')
                curated_gid = prev_af.get('curated_genre_id') or (
                    row_af['primary_genre_id'] if row_af['source_type'] in ('vocadb', 'touhoudb') else None
                )

    genres = list_genres(db_path=db_path)
    if not genres:
        raise RuntimeError('No genres seeded in database. Run backend.seed_data first.')

    report('downloading', 15, 'YouTube 오디오 스트림 추출 및 22kHz 디코딩 중...')
    with fetch_ephemeral_youtube_wav(url_or_id) as (wav_path, yt_meta):
        if extra_meta:
            for k, v in extra_meta.items():
                if v and not yt_meta.get(k):
                    yt_meta[k] = v
        if curated_gid:
            yt_meta.setdefault('explicit_genre_tags', []).append(curated_gid.replace('-', ' '))

        report('dsp_rhythm', 48, 'BPM·변박·16스텝 리듬·Viterbi 코드·EffNet 신경망 추출 중...')
        dsp_res = analyze_wav_file(wav_path)

        report('classifying', 84, '딥러닝 오디오 임베딩 + 57개 동인 장르 적합도(%) 산출 중...')
        clf_res = classify_track(genres, dsp_res, yt_meta)

    af_out = dict(dsp_res['audio_features'])
    if curated_gid:
        af_out['curated_genre_id'] = curated_gid
    af_out['genre_confidence'] = clf_res['confidence']
    af_out['low_confidence'] = clf_res['low_confidence']
    af_out['model_source'] = clf_res['model_source']
    af_out['vocal_type'] = clf_res['vocal_type']
    af_out['is_vocal'] = clf_res['is_vocal']
    af_out['vocal_prob'] = clf_res['vocal_prob']

    # At this point the `with` block exited and temporary audio files are 100% deleted.
    record = {
        'youtube_id': yt_meta['youtube_id'],
        'title': (extra_meta or {}).get('clean_title') or yt_meta['title'],
        'artist': (extra_meta or {}).get('clean_artist') or yt_meta['artist'],
        'circle_or_label': (extra_meta or {}).get('circle_or_label') or yt_meta.get('uploader', ''),
        'source_type': (extra_meta or {}).get('source_type') or 'youtube_analyzed',
        'thumbnail_url': yt_meta['thumbnail_url'],
        'duration_sec': dsp_res['duration_sec'] or yt_meta['duration_sec'],
        'bpm': dsp_res['bpm'],
        'bpm_stability': dsp_res['bpm_stability'],
        'is_soflan': dsp_res['is_soflan'],
        'musical_key': dsp_res['musical_key'],
        'scale_mode': dsp_res['scale_mode'],
        'rhythm_type': dsp_res['rhythm_type'],
        'primary_genre_id': clf_res['primary_genre_id'],
        'x': clf_res['x'],
        'y': clf_res['y'],
        'progression_summary': dsp_res['progression_summary'],
        'scenes': clf_res['scenes'],
        'genre_blend': clf_res['genre_blend'],
        'drum_grid': dsp_res['drum_grid'],
        'chords_timeline': dsp_res['chords_timeline'],
        'audio_features': af_out,
        'analyzed_audio': True,
    }

    with db_session(db_path) as conn:
        track_id = upsert_track(conn, record)

    report('done', 100, '분석 완료 및 2D 장르 지도 배치 완료!')
    saved = get_track(track_id, db_path=db_path)
    assert saved is not None
    return saved
