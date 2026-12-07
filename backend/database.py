"""
SQLite database layer for Rhythm Atlas (backend/database.py).
Stores the 50+ Doujin/Rhythm-Game genre taxonomy, tracks, chord timelines, and 2D coordinates.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DB_PATH = os.path.join(BASE_DIR, 'data', 'rhythm_atlas.db')


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL;')
    conn.execute('PRAGMA foreign_keys=ON;')
    return conn


@contextmanager
def db_session(db_path: str = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str = DB_PATH) -> None:
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS genres (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                name_ko TEXT NOT NULL,
                name_ja TEXT NOT NULL,
                cluster TEXT NOT NULL,
                cluster_label TEXT NOT NULL,
                color TEXT NOT NULL,
                x REAL NOT NULL,
                y REAL NOT NULL,
                bpm_min INTEGER NOT NULL,
                bpm_max INTEGER NOT NULL,
                bpm_typical INTEGER NOT NULL,
                time_sig TEXT NOT NULL,
                rhythm_type TEXT NOT NULL,
                description TEXT NOT NULL,
                diff_note TEXT NOT NULL,
                drum_grid_json TEXT NOT NULL,
                scales_json TEXT NOT NULL,
                progressions_json TEXT NOT NULL,
                traits_json TEXT NOT NULL,
                scenes_json TEXT NOT NULL,
                neighbors_json TEXT NOT NULL,
                open_db_tag TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                youtube_id TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                artist TEXT NOT NULL,
                circle_or_label TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL DEFAULT 'youtube_analyzed',
                thumbnail_url TEXT NOT NULL DEFAULT '',
                duration_sec REAL NOT NULL DEFAULT 0,
                bpm REAL NOT NULL DEFAULT 0,
                bpm_stability REAL NOT NULL DEFAULT 1.0,
                is_soflan INTEGER NOT NULL DEFAULT 0,
                musical_key TEXT NOT NULL DEFAULT '',
                scale_mode TEXT NOT NULL DEFAULT '',
                rhythm_type TEXT NOT NULL DEFAULT '',
                primary_genre_id TEXT NOT NULL,
                x REAL NOT NULL,
                y REAL NOT NULL,
                progression_summary TEXT NOT NULL DEFAULT '',
                scenes_json TEXT NOT NULL DEFAULT '[]',
                genre_blend_json TEXT NOT NULL DEFAULT '[]',
                drum_grid_json TEXT NOT NULL DEFAULT '{}',
                chords_timeline_json TEXT NOT NULL DEFAULT '[]',
                audio_features_json TEXT NOT NULL DEFAULT '{}',
                analyzed_audio INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (primary_genre_id) REFERENCES genres(id)
            );

            CREATE INDEX IF NOT EXISTS idx_tracks_genre ON tracks(primary_genre_id);
            CREATE INDEX IF NOT EXISTS idx_tracks_analyzed ON tracks(analyzed_audio);
            """
        )


def _row_to_genre(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    for k in ('drum_grid', 'scales', 'progressions', 'traits', 'scenes', 'neighbors'):
        raw = d.pop(f'{k}_json', None)
        d[k] = json.loads(raw) if raw else ([] if k != 'drum_grid' else {})
    return d


def _row_to_track(row: sqlite3.Row, include_timeline: bool = False) -> Dict[str, Any]:
    d = dict(row)
    d['is_soflan'] = bool(d['is_soflan'])
    d['analyzed_audio'] = bool(d['analyzed_audio'])
    raw_af = d.pop('audio_features_json', '{}')
    af_full = json.loads(raw_af) if raw_af else {}
    if include_timeline:
        # Omit bulky 1280-d float array from UI JSON while preserving style predictions & tags
        af_clean = {k: v for k, v in af_full.items() if k not in ('effnet_emb', 'discogs400_top_idx')}
        d['audio_features'] = af_clean
    else:
        d['audio_features'] = {
            'progression_tags': af_full.get('progression_tags', []),
            'genre_confidence': af_full.get('genre_confidence'),
            'low_confidence': af_full.get('low_confidence', False),
            'model_source': af_full.get('model_source', ''),
            'user_edited_chords': af_full.get('user_edited_chords', 0),
            'vocal_type': af_full.get('vocal_type', ''),
            'is_vocal': af_full.get('is_vocal'),
            'vocal_prob': af_full.get('vocal_prob'),
        }
    for k in ('scenes', 'genre_blend', 'drum_grid'):
        raw = d.pop(f'{k}_json', None)
        d[k] = json.loads(raw) if raw else ([] if k in ('scenes', 'genre_blend') else {})
    raw_tl = d.pop('chords_timeline_json', '[]')
    if include_timeline:
        d['chords_timeline'] = json.loads(raw_tl) if raw_tl else []
    else:
        tl = json.loads(raw_tl) if raw_tl else []
        d['chord_count'] = len(tl)
    return d


def upsert_genre(conn: sqlite3.Connection, g: Dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO genres (
            id, name, name_ko, name_ja, cluster, cluster_label, color, x, y,
            bpm_min, bpm_max, bpm_typical, time_sig, rhythm_type, description, diff_note,
            drum_grid_json, scales_json, progressions_json, traits_json, scenes_json, neighbors_json, open_db_tag
        ) VALUES (
            :id, :name, :name_ko, :name_ja, :cluster, :cluster_label, :color, :x, :y,
            :bpm_min, :bpm_max, :bpm_typical, :time_sig, :rhythm_type, :description, :diff_note,
            :drum_grid_json, :scales_json, :progressions_json, :traits_json, :scenes_json, :neighbors_json, :open_db_tag
        )
        ON CONFLICT(id) DO UPDATE SET
            name=excluded.name,
            name_ko=excluded.name_ko,
            name_ja=excluded.name_ja,
            cluster=excluded.cluster,
            cluster_label=excluded.cluster_label,
            color=excluded.color,
            x=excluded.x,
            y=excluded.y,
            bpm_min=excluded.bpm_min,
            bpm_max=excluded.bpm_max,
            bpm_typical=excluded.bpm_typical,
            time_sig=excluded.time_sig,
            rhythm_type=excluded.rhythm_type,
            description=excluded.description,
            diff_note=excluded.diff_note,
            drum_grid_json=excluded.drum_grid_json,
            scales_json=excluded.scales_json,
            progressions_json=excluded.progressions_json,
            traits_json=excluded.traits_json,
            scenes_json=excluded.scenes_json,
            neighbors_json=excluded.neighbors_json,
            open_db_tag=excluded.open_db_tag
        """,
        {
            'id': g['id'],
            'name': g['name'],
            'name_ko': g['name_ko'],
            'name_ja': g['name_ja'],
            'cluster': g['cluster'],
            'cluster_label': g['cluster_label'],
            'color': g['color'],
            'x': float(g['x']),
            'y': float(g['y']),
            'bpm_min': int(g['bpm_min']),
            'bpm_max': int(g['bpm_max']),
            'bpm_typical': int(g['bpm_typical']),
            'time_sig': g.get('time_sig', '4/4'),
            'rhythm_type': g['rhythm_type'],
            'description': g['description'],
            'diff_note': g.get('diff_note', ''),
            'drum_grid_json': json.dumps(g['drum_grid'], ensure_ascii=False),
            'scales_json': json.dumps(g['scales'], ensure_ascii=False),
            'progressions_json': json.dumps(g['progressions'], ensure_ascii=False),
            'traits_json': json.dumps(g['traits'], ensure_ascii=False),
            'scenes_json': json.dumps(g['scenes'], ensure_ascii=False),
            'neighbors_json': json.dumps(g['neighbors'], ensure_ascii=False),
            'open_db_tag': g.get('open_db_tag', ''),
        },
    )


def upsert_track(conn: sqlite3.Connection, t: Dict[str, Any]) -> int:
    conn.execute(
        """
        INSERT INTO tracks (
            youtube_id, title, artist, circle_or_label, source_type, thumbnail_url,
            duration_sec, bpm, bpm_stability, is_soflan, musical_key, scale_mode,
            rhythm_type, primary_genre_id, x, y, progression_summary,
            scenes_json, genre_blend_json, drum_grid_json, chords_timeline_json,
            audio_features_json, analyzed_audio
        ) VALUES (
            :youtube_id, :title, :artist, :circle_or_label, :source_type, :thumbnail_url,
            :duration_sec, :bpm, :bpm_stability, :is_soflan, :musical_key, :scale_mode,
            :rhythm_type, :primary_genre_id, :x, :y, :progression_summary,
            :scenes_json, :genre_blend_json, :drum_grid_json, :chords_timeline_json,
            :audio_features_json, :analyzed_audio
        )
        ON CONFLICT(youtube_id) DO UPDATE SET
            title=excluded.title,
            artist=excluded.artist,
            circle_or_label=CASE WHEN excluded.circle_or_label != '' THEN excluded.circle_or_label ELSE tracks.circle_or_label END,
            source_type=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.source_type ELSE excluded.source_type END,
            thumbnail_url=CASE WHEN excluded.thumbnail_url != '' THEN excluded.thumbnail_url ELSE tracks.thumbnail_url END,
            duration_sec=CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE tracks.duration_sec END,
            bpm=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.bpm WHEN excluded.bpm > 0 THEN excluded.bpm ELSE tracks.bpm END,
            bpm_stability=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.bpm_stability ELSE excluded.bpm_stability END,
            is_soflan=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.is_soflan ELSE excluded.is_soflan END,
            musical_key=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.musical_key WHEN excluded.musical_key != '' THEN excluded.musical_key ELSE tracks.musical_key END,
            scale_mode=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.scale_mode WHEN excluded.scale_mode != '' THEN excluded.scale_mode ELSE tracks.scale_mode END,
            rhythm_type=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.rhythm_type WHEN excluded.rhythm_type != '' THEN excluded.rhythm_type ELSE tracks.rhythm_type END,
            primary_genre_id=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.primary_genre_id ELSE excluded.primary_genre_id END,
            x=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.x ELSE excluded.x END,
            y=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.y ELSE excluded.y END,
            progression_summary=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.progression_summary WHEN excluded.progression_summary != '' THEN excluded.progression_summary ELSE tracks.progression_summary END,
            scenes_json=excluded.scenes_json,
            genre_blend_json=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.genre_blend_json ELSE excluded.genre_blend_json END,
            drum_grid_json=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.drum_grid_json ELSE excluded.drum_grid_json END,
            chords_timeline_json=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.chords_timeline_json ELSE excluded.chords_timeline_json END,
            audio_features_json=CASE WHEN tracks.analyzed_audio = 1 AND excluded.analyzed_audio = 0 THEN tracks.audio_features_json ELSE excluded.audio_features_json END,
            analyzed_audio=MAX(tracks.analyzed_audio, excluded.analyzed_audio)
        """,
        {
            'youtube_id': t['youtube_id'],
            'title': t['title'],
            'artist': t.get('artist', 'Unknown'),
            'circle_or_label': t.get('circle_or_label', ''),
            'source_type': t.get('source_type', 'youtube_analyzed'),
            'thumbnail_url': t.get('thumbnail_url', f"https://i.ytimg.com/vi/{t['youtube_id']}/hqdefault.jpg"),
            'duration_sec': float(t.get('duration_sec', 0.0)),
            'bpm': round(float(t.get('bpm', 0.0)), 1),
            'bpm_stability': round(float(t.get('bpm_stability', 1.0)), 3),
            'is_soflan': 1 if t.get('is_soflan') else 0,
            'musical_key': t.get('musical_key', ''),
            'scale_mode': t.get('scale_mode', ''),
            'rhythm_type': t.get('rhythm_type', ''),
            'primary_genre_id': t['primary_genre_id'],
            'x': round(float(t['x']), 2),
            'y': round(float(t['y']), 2),
            'progression_summary': t.get('progression_summary', ''),
            'scenes_json': json.dumps(t.get('scenes', []), ensure_ascii=False),
            'genre_blend_json': json.dumps(t.get('genre_blend', []), ensure_ascii=False),
            'drum_grid_json': json.dumps(t.get('drum_grid', {}), ensure_ascii=False),
            'chords_timeline_json': json.dumps(t.get('chords_timeline', []), ensure_ascii=False),
            'audio_features_json': json.dumps(t.get('audio_features', {}), ensure_ascii=False),
            'analyzed_audio': 1 if t.get('analyzed_audio') else 0,
        },
    )
    row = conn.execute('SELECT id FROM tracks WHERE youtube_id = ?', (t['youtube_id'],)).fetchone()
    return int(row['id'])


def list_genres(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT g.*, COUNT(t.id) AS track_count
            FROM genres g
            LEFT JOIN tracks t ON t.primary_genre_id = g.id
            GROUP BY g.id
            ORDER BY g.cluster, g.bpm_typical DESC
            """
        ).fetchall()
        return [_row_to_genre(r) for r in rows]


def list_tracks(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute('SELECT * FROM tracks ORDER BY analyzed_audio DESC, id DESC').fetchall()
        return [_row_to_track(r, include_timeline=False) for r in rows]


def get_track(track_id: int, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    with db_session(db_path) as conn:
        row = conn.execute('SELECT * FROM tracks WHERE id = ?', (track_id,)).fetchone()
        return _row_to_track(row, include_timeline=True) if row else None


def get_track_by_youtube_id(youtube_id: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    with db_session(db_path) as conn:
        row = conn.execute('SELECT * FROM tracks WHERE youtube_id = ?', (youtube_id,)).fetchone()
        return _row_to_track(row, include_timeline=True) if row else None
