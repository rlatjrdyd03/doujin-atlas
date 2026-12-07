"""
FastAPI Backend Server for Rhythm Atlas (backend/app.py).

Endpoints:
  GET  /api/bootstrap        -> Full initial state (57 genres + tracks + cluster summary)
  GET  /api/genres           -> All genres with track counts
  GET  /api/tracks           -> All tracks (lightweight list for map rendering)
  GET  /api/tracks/{id}      -> Single track including full bar-by-bar `chords_timeline`
  POST /api/analyze          -> Enqueue YouTube URL / Playlist / Track DSP upgrade job
  GET  /api/jobs/{job_id}    -> Live job progress & completed track payload
  POST /api/collect-opendb   -> Trigger background VocaDB/TouhouDB Open-API collection
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .analyzer.dsp import NOTE_NAMES, chord_to_roman_token, detect_named_progressions_from_degrees
from .analyzer.youtube import extract_playlist_entries
from .database import DB_PATH, db_session, get_track, list_genres, list_tracks
from .pipeline import analyze_and_store_youtube
from .seed_data import seed_all_genres

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FRONTEND_DIR = os.path.join(ROOT_DIR, 'frontend')

app = FastAPI(title='Rhythm Atlas API', version='1.0.0')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

executor = ThreadPoolExecutor(max_workers=2)
jobs_lock = threading.Lock()
JOBS: Dict[str, Dict[str, Any]] = {}


class AnalyzeRequest(BaseModel):
    url: Optional[str] = None
    track_id: Optional[int] = None
    force: bool = False
    playlist_limit: int = 10
    expected_genre_id: Optional[str] = None


class CollectOpenDBRequest(BaseModel):
    per_tag: int = 2
    max_queries: int = 25


class ChordEditPatch(BaseModel):
    index: int
    chord: str


class UpdateChordsRequest(BaseModel):
    edits: List[ChordEditPatch]
    musical_key: Optional[str] = None


class SetTrackGenreRequest(BaseModel):
    genre_id: str
    vocal_type: Optional[str] = None  # 'vocal_synth' | 'vocal_human' | 'instrumental'


@app.on_event('startup')
def on_startup() -> None:
    seed_all_genres(DB_PATH)


def _update_job(job_id: str, **kwargs: Any) -> None:
    with jobs_lock:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)


def _stamp_verified_genre(track_id: int, genre_id: str) -> None:
    genres = list_genres(DB_PATH)
    gmap = {g['id']: g for g in genres}
    if genre_id not in gmap:
        return
    tg = gmap[genre_id]
    with db_session(DB_PATH) as conn:
        row = conn.execute('SELECT audio_features_json, genre_blend_json FROM tracks WHERE id=?', (track_id,)).fetchone()
        if not row:
            return
        af = json.loads(row['audio_features_json'] or '{}')
        af['user_verified_genre_id'] = genre_id
        af['curated_genre_id'] = genre_id
        af['curated_tag_votes'] = 999
        af['low_confidence'] = False
        af['genre_confidence'] = 0.99
        old_b = [b for b in json.loads(row['genre_blend_json'] or '[]') if b.get('genre_id') != genre_id][:3]
        s_old = sum(float(b.get('score', 0.1)) for b in old_b) or 1.0
        new_b = [{
            'genre_id': genre_id,
            'name': tg['name'],
            'name_ko': tg['name_ko'],
            'color': tg['color'],
            'score': 0.64 if old_b else 1.0,
            'affinity_pct': 99,
            'low_precision': False,
        }]
        wx = float(tg['x']) * (0.64 if old_b else 1.0)
        wy = float(tg['y']) * (0.64 if old_b else 1.0)
        for b in old_b:
            w = round(0.36 * (float(b.get('score', 0.1)) / s_old), 3)
            b['score'] = w
            new_b.append(b)
            bg = gmap.get(b['genre_id'])
            if bg:
                wx += float(bg['x']) * w
                wy += float(bg['y']) * w
        conn.execute(
            'UPDATE tracks SET primary_genre_id=?, x=?, y=?, genre_blend_json=?, audio_features_json=? WHERE id=?',
            (genre_id, round(wx, 2), round(wy, 2), json.dumps(new_b, ensure_ascii=False), json.dumps(af, ensure_ascii=False), track_id),
        )


def _retrain_head_quiet() -> None:
    try:
        import sys
        if ROOT_DIR not in sys.path:
            sys.path.insert(0, ROOT_DIR)
        from tools.train_genre_head import train_and_evaluate
        train_and_evaluate(DB_PATH, refresh_tracks=True)
    except Exception:
        pass


def _run_analysis_job(job_id: str, req: AnalyzeRequest) -> None:
    try:
        if req.track_id is not None:
            existing = get_track(req.track_id, DB_PATH)
            if not existing:
                raise RuntimeError(f'Track #{req.track_id} not found')
            res = analyze_and_store_youtube(
                existing['youtube_id'],
                db_path=DB_PATH,
                force_reanalyze=True,
                extra_meta={
                    'clean_title': existing['title'],
                    'clean_artist': existing['artist'],
                    'circle_or_label': existing.get('circle_or_label', ''),
                    'source_type': existing.get('source_type', 'youtube_analyzed'),
                },
                on_progress=lambda st, pct, msg: _update_job(job_id, status='running', stage=st, progress=pct, message=msg),
            )
            _update_job(job_id, status='done', stage='done', progress=100, message='정밀 오디오 분석 완료!', track=res)
            return

        url = (req.url or '').strip()
        if not url:
            raise RuntimeError('YouTube URL이 비어 있습니다.')

        if 'list=' in url and 'watch?v=' not in url:
            _update_job(job_id, status='running', stage='playlist', progress=8, message='재생목록 트랙 목록을 불러오는 중...')
            entries = extract_playlist_entries(url, limit=max(1, min(30, req.playlist_limit)))
            if not entries:
                raise RuntimeError('재생목록에서 영상을 찾지 못했습니다.')
            last_track = None
            for idx, e in enumerate(entries, 1):
                base_pct = int(10 + 85 * (idx - 1) / len(entries))
                _update_job(
                    job_id,
                    status='running',
                    stage='playlist_item',
                    progress=base_pct,
                    message=f"[{idx}/{len(entries)}] '{e['title'][:36]}' 오디오 분석 중...",
                )
                last_track = analyze_and_store_youtube(e['youtube_id'], db_path=DB_PATH, force_reanalyze=req.force)
                if req.expected_genre_id and last_track:
                    _stamp_verified_genre(last_track['id'], req.expected_genre_id)
            if req.expected_genre_id:
                _retrain_head_quiet()
                if last_track:
                    last_track = get_track(last_track['id'], DB_PATH)
            _update_job(
                job_id,
                status='done',
                stage='done',
                progress=100,
                message=f'재생목록 {len(entries)}곡 분석 및 {"모델 재학습" if req.expected_genre_id else "지도 배치"} 완료!',
                track=last_track,
                imported_count=len(entries),
            )
            return

        res = analyze_and_store_youtube(
            url,
            db_path=DB_PATH,
            force_reanalyze=req.force,
            on_progress=lambda st, pct, msg: _update_job(job_id, status='running', stage=st, progress=pct, message=msg),
        )
        if req.expected_genre_id:
            _stamp_verified_genre(res['id'], req.expected_genre_id)
            _retrain_head_quiet()
            res = get_track(res['id'], DB_PATH) or res
        _update_job(job_id, status='done', stage='done', progress=100, message='분석 및 반영 완료!', track=res)
    except Exception as exc:
        _update_job(job_id, status='error', stage='error', message=str(exc))


def _run_opendb_job(job_id: str, per_tag: int, max_queries: int) -> None:
    try:
        import sys
        if ROOT_DIR not in sys.path:
            sys.path.insert(0, ROOT_DIR)
        from tools.collect_open_db import collect_from_open_dbs
        _update_job(job_id, status='running', stage='opendb', progress=25, message='VocaDB / TouhouDB 오픈 API에서 동인·리듬게임 트랙 수집 중...')
        cnt = collect_from_open_dbs(per_tag=per_tag, max_queries=max_queries, db_path=DB_PATH)
        _update_job(job_id, status='done', stage='done', progress=100, message=f'오픈 DB에서 {cnt}곡 수집 완료!', imported_count=cnt)
    except Exception as exc:
        _update_job(job_id, status='error', stage='error', message=str(exc))


@app.get('/api/bootstrap')
def api_bootstrap() -> Dict[str, Any]:
    genres = list_genres(DB_PATH)
    tracks = list_tracks(DB_PATH)
    clusters = {}
    for g in genres:
        cid = g['cluster']
        if cid not in clusters:
            clusters[cid] = {
                'id': cid,
                'label': g['cluster_label'],
                'color': g['color'],
                'count': 0,
            }
        clusters[cid]['count'] += 1
    return {
        'genres': genres,
        'tracks': tracks,
        'clusters': list(clusters.values()),
        'stats': {
            'genre_count': len(genres),
            'track_count': len(tracks),
            'analyzed_count': sum(1 for t in tracks if t.get('analyzed_audio')),
        },
    }


@app.get('/api/genres')
def api_genres() -> Dict[str, Any]:
    return {'genres': list_genres(DB_PATH)}


@app.get('/api/tracks')
def api_tracks() -> Dict[str, Any]:
    return {'tracks': list_tracks(DB_PATH)}


@app.get('/api/tracks/{track_id}')
def api_track_detail(track_id: int) -> Dict[str, Any]:
    t = get_track(track_id, DB_PATH)
    if not t:
        raise HTTPException(status_code=404, detail='Track not found')
    return t


@app.patch('/api/tracks/{track_id}/chords')
def api_update_track_chords(track_id: int, req: UpdateChordsRequest) -> Dict[str, Any]:
    with db_session(DB_PATH) as conn:
        row = conn.execute(
            'SELECT musical_key, scale_mode, chords_timeline_json, audio_features_json, progression_summary FROM tracks WHERE id=?',
            (track_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail='Track not found')

        tl = json.loads(row['chords_timeline_json'] or '[]')
        af = json.loads(row['audio_features_json'] or '{}')
        mkey = (req.musical_key or row['musical_key'] or 'C Major').strip()
        smode = row['scale_mode'] or ('Natural Minor' if 'Minor' in mkey else 'Major')
        root_token = mkey.split()[0] if mkey else 'C'
        key_root = NOTE_NAMES.index(root_token) if root_token in NOTE_NAMES else int(af.get('key_root', 0))

        edited_cnt = int(af.get('user_edited_chords', 0))
        for patch in req.edits:
            if 0 <= patch.index < len(tl):
                clean_c = patch.chord.strip()
                if clean_c:
                    tl[patch.index]['chord'] = clean_c
                    tl[patch.index]['roman'] = chord_to_roman_token(clean_c, key_root, smode)
                    tl[patch.index]['edited'] = True
                    tl[patch.index]['conf'] = 1.0
                    edited_cnt += 1

        # Recompute progression tags & summary after user edits
        deg_seq: List[int] = []
        for item in tl:
            base = str(item.get('chord') or '').split('/')[0]
            r_str = base[:2] if len(base) >= 2 and base[1] == '#' else base[:1]
            if r_str in NOTE_NAMES:
                deg = (NOTE_NAMES.index(r_str) - key_root) % 12
                if not deg_seq or deg_seq[-1] != deg:
                    deg_seq.append(deg)

        prog_tags, prog_summary = detect_named_progressions_from_degrees(deg_seq[:48], smode)
        if not prog_summary and row['progression_summary']:
            prog_summary = row['progression_summary']
        af['progression_tags'] = prog_tags
        af['user_edited_chords'] = edited_cnt

        conn.execute(
            'UPDATE tracks SET musical_key=?, progression_summary=?, chords_timeline_json=?, audio_features_json=? WHERE id=?',
            (
                mkey,
                prog_summary,
                json.dumps(tl, ensure_ascii=False),
                json.dumps(af, ensure_ascii=False),
                track_id,
            ),
        )

    updated = get_track(track_id, DB_PATH)
    assert updated is not None
    return updated


@app.patch('/api/tracks/{track_id}/genre')
def api_set_track_ground_truth_genre(track_id: int, req: SetTrackGenreRequest) -> Dict[str, Any]:
    """
    Sets human-verified ground-truth `genre_id` (and optional `vocal_type`) on a track,
    immediately retrains `rhythm_atlas_genre_head.pkl` (<0.2s) over all EffNet embeddings,
    and refreshes predictions!
    """
    genres = list_genres(DB_PATH)
    gmap = {g['id']: g for g in genres}
    if req.genre_id not in gmap:
        raise HTTPException(status_code=400, detail=f'Unknown genre_id: {req.genre_id}')

    target_g = gmap[req.genre_id]
    with db_session(DB_PATH) as conn:
        row = conn.execute('SELECT audio_features_json, genre_blend_json FROM tracks WHERE id=?', (track_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail='Track not found')
        af = json.loads(row['audio_features_json'] or '{}')
        af['user_verified_genre_id'] = req.genre_id
        af['curated_genre_id'] = req.genre_id
        af['curated_tag_votes'] = 999
        af['low_confidence'] = False
        af['genre_confidence'] = 0.99
        if req.vocal_type in ('vocal_synth', 'vocal_human', 'instrumental'):
            af['vocal_type'] = req.vocal_type
            af['is_vocal'] = (req.vocal_type != 'instrumental')

        # Put verified genre at 100% top of blend while preserving secondary audio affinities
        old_blend = [b for b in json.loads(row['genre_blend_json'] or '[]') if b.get('genre_id') != req.genre_id][:3]
        rem_w = 0.36
        s_old = sum(float(b.get('score', 0.1)) for b in old_blend) or 1.0
        new_blend = [{
            'genre_id': target_g['id'],
            'name': target_g['name'],
            'name_ko': target_g['name_ko'],
            'color': target_g['color'],
            'score': 0.64 if old_blend else 1.0,
            'affinity_pct': 99,
            'low_precision': False,
        }]
        wx = float(target_g['x']) * (0.64 if old_blend else 1.0)
        wy = float(target_g['y']) * (0.64 if old_blend else 1.0)
        for b in old_blend:
            w = round(rem_w * (float(b.get('score', 0.1)) / s_old), 3)
            b['score'] = w
            new_blend.append(b)
            bg = gmap.get(b['genre_id'])
            if bg:
                wx += float(bg['x']) * w
                wy += float(bg['y']) * w

        conn.execute(
            'UPDATE tracks SET primary_genre_id=?, x=?, y=?, genre_blend_json=?, audio_features_json=? WHERE id=?',
            (
                req.genre_id,
                round(wx, 2),
                round(wy, 2),
                json.dumps(new_blend, ensure_ascii=False),
                json.dumps(af, ensure_ascii=False),
                track_id,
            ),
        )

    # Retrain ML head synchronously (~0.15s) so every similar track benefits immediately
    try:
        import sys
        if ROOT_DIR not in sys.path:
            sys.path.insert(0, ROOT_DIR)
        from tools.train_genre_head import train_and_evaluate
        train_stats = train_and_evaluate(DB_PATH, refresh_tracks=True)
    except Exception as exc:
        train_stats = {'error': str(exc)}

    updated = get_track(track_id, DB_PATH)
    assert updated is not None
    return {
        'track': updated,
        'model_stats': {
            'n_samples': train_stats.get('n_samples'),
            'n_genres_covered': train_stats.get('n_genres_covered'),
            'cv_top1_acc': train_stats.get('cv_top1_acc'),
            'cv_top3_acc': train_stats.get('cv_top3_acc'),
        },
    }


@app.post('/api/analyze')
def api_analyze(req: AnalyzeRequest) -> Dict[str, Any]:
    if not req.url and req.track_id is None:
        raise HTTPException(status_code=400, detail='Provide either `url` or `track_id`')
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        JOBS[job_id] = {
            'job_id': job_id,
            'status': 'queued',
            'stage': 'queued',
            'progress': 5,
            'message': '분석 대기열에 등록되었습니다...',
            'track': None,
        }
    executor.submit(_run_analysis_job, job_id, req)
    return {'job_id': job_id}


@app.post('/api/collect-opendb')
def api_collect_opendb(req: CollectOpenDBRequest) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        JOBS[job_id] = {
            'job_id': job_id,
            'status': 'queued',
            'stage': 'opendb',
            'progress': 10,
            'message': '오픈 DB 수집 시작 중...',
        }
    executor.submit(_run_opendb_job, job_id, max(1, min(5, req.per_tag)), max(1, min(40, req.max_queries)))
    return {'job_id': job_id}


@app.get('/api/jobs/{job_id}')
def api_job_status(job_id: str) -> Dict[str, Any]:
    with jobs_lock:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail='Job not found')
        return dict(job)


if os.path.isdir(FRONTEND_DIR):
    app.mount('/assets', StaticFiles(directory=FRONTEND_DIR), name='assets')


@app.get('/')
def serve_index() -> FileResponse:
    return FileResponse(os.path.join(FRONTEND_DIR, 'index.html'))
