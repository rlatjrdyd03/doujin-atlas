"""
Open Doujin & Rhythm-Game Music DB Collector (tools/collect_open_db.py).

Queries public CC-licensed REST APIs:
  - VocaDB (https://vocadb.net/api) — Vocaloid, M3, BMS, Project Sekai, maimai, Indie Electronic
  - TouhouDB (https://touhoudb.com/api) — Touhou Eurobeat, Symphonic Metal, J-Core, Artcore, M3 Circles
  - UtaiteDB (https://utaitedb.net/api) — Doujin Vocal & Indie Subculture

Fetches top-rated songs per genre tag that have official YouTube PVs, maps their genre tags
through `classify_track`, and populates `data/rhythm_atlas.db`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional

import requests

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.analyzer.classifier import classify_track
from backend.analyzer.youtube import extract_youtube_id
from backend.database import DB_PATH, db_session, list_genres, upsert_track
from backend.seed_data import seed_all_genres

HEADERS = {
    'User-Agent': 'RhythmAtlas/1.0 (Doujin & Rhythm-Game Genre Map Educational Explorer)'
}

# Curated queries across VocaDB & TouhouDB covering diverse Doujin & Rhythm-Game genres
OPEN_DB_QUERIES: List[Dict[str, Any]] = [
    {'api': 'https://vocadb.net/api',   'tag': 'artcore',            'target_genre': 'artcore',              'scenes': ['BMS/BOF', 'Vocaloid', 'M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'j-core',             'target_genre': 'j-core',               'scenes': ['M3', 'Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'uk hardcore',        'target_genre': 'uk-hardcore',          'scenes': ['M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'happy hardcore',     'target_genre': 'happy-hardcore',       'scenes': ['M3', 'Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'speedcore',          'target_genre': 'speedcore',            'scenes': ['BMS/BOF', 'M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'frenchcore',         'target_genre': 'frenchcore',           'scenes': ['M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'drum and bass',      'target_genre': 'liquid-dnb',           'scenes': ['Vocaloid', 'M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'breakcore',          'target_genre': 'breakcore',            'scenes': ['M3', 'Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'dubstep',            'target_genre': 'brostep',              'scenes': ['Vocaloid', 'M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'kawaii future bass', 'target_genre': 'kawaii-future-bass',   'scenes': ['M3', 'Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'future core',        'target_genre': 'future-core',          'scenes': ['M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'denpa',              'target_genre': 'denpa',                'scenes': ['Vocaloid', 'maimai']},
    {'api': 'https://vocadb.net/api',   'tag': 'chiptune',           'target_genre': 'chiptune',             'scenes': ['Vocaloid', 'M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'electro swing',      'target_genre': 'electro-swing',        'scenes': ['Vocaloid', 'Project Sekai']},
    {'api': 'https://vocadb.net/api',   'tag': 'shibuya-kei',        'target_genre': 'shibuya-kei',          'scenes': ['Vocaloid', 'M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'future funk',        'target_genre': 'city-pop',             'scenes': ['M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'synthwave',          'target_genre': 'synthwave',            'scenes': ['Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'psytrance',          'target_genre': 'hi-tech-psytrance',    'scenes': ['M3', 'BMS/BOF']},
    {'api': 'https://vocadb.net/api',   'tag': 'trance',             'target_genre': 'uplifting-trance',     'scenes': ['Vocaloid', 'M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'hardstyle',          'target_genre': 'hardstyle',            'scenes': ['M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'Jersey club',        'target_genre': 'jersey-club',          'scenes': ['Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'UK garage',          'target_genre': 'uk-garage',            'scenes': ['Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'hyperpop',           'target_genre': 'dariacore',            'scenes': ['Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'gothic',             'target_genre': 'gothic-hardcore',      'scenes': ['Vocaloid', 'M3']},
    {'api': 'https://vocadb.net/api',   'tag': 'baroque pop',        'target_genre': 'baroque-pop',          'scenes': ['Vocaloid', 'Project Sekai']},
    {'api': 'https://vocadb.net/api',   'tag': 'math rock',          'target_genre': 'math-rock',            'scenes': ['Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'Vocaloid rock',      'target_genre': 'vocaloid-rock',        'scenes': ['Project Sekai', 'Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'progressive metal',  'target_genre': 'prog-djent',           'scenes': ['Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'jazz fusion',        'target_genre': 'jazz-fusion',          'scenes': ['M3', 'Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'folktronica',        'target_genre': 'doujin-folktronica',   'scenes': ['M3', 'Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'shoegaze',           'target_genre': 'post-rock',            'scenes': ['Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'IDM',                'target_genre': 'idm-glitch',           'scenes': ['M3', 'Vocaloid']},
    {'api': 'https://vocadb.net/api',   'tag': 'electropop',         'target_genre': 'vocaloid-pop',         'scenes': ['Project Sekai', 'Vocaloid']},
    {'api': 'https://touhoudb.com/api', 'tag': 'eurobeat',           'target_genre': 'eurobeat',             'scenes': ['Touhou', 'M3', 'maimai']},
    {'api': 'https://touhoudb.com/api', 'tag': 'symphonic metal',    'target_genre': 'symphonic-metal',      'scenes': ['Touhou', 'M3', 'GITADORA']},
    {'api': 'https://touhoudb.com/api', 'tag': 'trance',             'target_genre': 'full-on-psytrance',    'scenes': ['Touhou', 'M3']},
    {'api': 'https://touhoudb.com/api', 'tag': 'traditional',        'target_genre': 'oriental-core',        'scenes': ['Touhou', 'M3', 'Taiko']},
    {'api': 'https://touhoudb.com/api', 'tag': 'classical',          'target_genre': 'renaissance-hardcore', 'scenes': ['Touhou', 'M3']},
    {'api': 'https://touhoudb.com/api', 'tag': 'orchestral',         'target_genre': 'orchestral-boss',      'scenes': ['Touhou', 'M3']},
    {'api': 'https://touhoudb.com/api', 'tag': 'jazz',               'target_genre': 'ragtime-boss',         'scenes': ['Touhou', 'M3']},
]


def _resolve_tag_id(session: requests.Session, api_base: str, tag_name: str) -> Optional[int]:
    try:
        r = session.get(
            f'{api_base}/tags',
            params={'query': tag_name, 'nameMatchMode': 'Exact', 'maxResults': 5},
            timeout=10,
        )
        if r.status_code != 200:
            return None
        items = r.json().get('items') or []
        if items:
            return int(items[0]['id'])
        # Fallback partial match
        r2 = session.get(
            f'{api_base}/tags',
            params={'query': tag_name, 'nameMatchMode': 'Auto', 'maxResults': 3},
            timeout=10,
        )
        items2 = r2.json().get('items') or []
        return int(items2[0]['id']) if items2 else None
    except Exception:
        return None


def _fetch_songs_for_tag(session: requests.Session, api_base: str, tag_id: int, per_tag: int = 4) -> List[Dict[str, Any]]:
    try:
        r = session.get(
            f'{api_base}/songs',
            params={
                'tagId[]': tag_id,
                'pvServices': 'Youtube',
                'sort': 'RatingScore',
                'fields': 'PVs,Tags,ThumbUrl',
                'maxResults': max(20, per_tag * 8),
            },
            timeout=12,
        )
        if r.status_code != 200:
            return []
        return r.json().get('items') or []
    except Exception:
        return []


def collect_from_open_dbs(per_tag: int = 3, max_queries: int = 40, db_path: str = DB_PATH) -> int:
    seed_all_genres(db_path)
    genres = list_genres(db_path)
    genre_by_id = {g['id']: g for g in genres}

    session = requests.Session()
    session.headers.update(HEADERS)

    inserted = 0
    seen_yt = set()

    for q_idx, q in enumerate(OPEN_DB_QUERIES[:max_queries], 1):
        api_base = q['api']
        tag_name = q['tag']
        target_gid = q['target_genre']
        source_type = 'touhoudb' if 'touhoudb' in api_base else 'vocadb'

        tag_id = _resolve_tag_id(session, api_base, tag_name)
        if not tag_id:
            continue

        songs = _fetch_songs_for_tag(session, api_base, tag_id, per_tag=per_tag)
        added_here = 0

        with db_session(db_path) as conn:
            for s in songs:
                if added_here >= per_tag:
                    break
                pvs = s.get('pvs') or []
                yt_vid = None
                for pv in pvs:
                    if pv.get('service') == 'Youtube' and not pv.get('disabled'):
                        yt_vid = extract_youtube_id(str(pv.get('url') or pv.get('pvId') or ''))
                        if yt_vid:
                            break
                if not yt_vid or yt_vid in seen_yt:
                    continue
                seen_yt.add(yt_vid)

                existing_row = conn.execute(
                    'SELECT analyzed_audio FROM tracks WHERE youtube_id = ?',
                    (yt_vid,),
                ).fetchone()
                if existing_row and existing_row['analyzed_audio']:
                    added_here += 1
                    continue

                # Require the target genre tag itself to have >= 2 community votes (or >= 1 on smaller TouhouDB)
                # so popular off-genre songs with 1 stray user tag are rejected!
                raw_tags = s.get('tags') or []
                target_votes = 0
                verified_song_tags: List[str] = []
                min_votes = 1 if source_type == 'touhoudb' else 2
                for t_obj in raw_tags:
                    if not isinstance(t_obj, dict) or not isinstance(t_obj.get('tag'), dict):
                        continue
                    tname = str(t_obj['tag'].get('name') or '').lower()
                    tcnt = int(t_obj.get('count') or 0)
                    if tname == tag_name.lower() or int(t_obj['tag'].get('id') or -1) == tag_id:
                        target_votes = max(target_votes, tcnt)
                    if tcnt >= min_votes and tname:
                        verified_song_tags.append(tname)

                if target_votes < min_votes:
                    continue

                target_g = genre_by_id.get(target_gid)
                est_bpm = float(target_g['bpm_typical']) if target_g else 160.0

                meta = {
                    'youtube_id': yt_vid,
                    'title': s.get('defaultName') or s.get('name') or yt_vid,
                    'artist': s.get('artistString') or 'Unknown',
                    'source_type': source_type,
                    'explicit_genre_tags': [tag_name.lower(), target_gid.replace('-', ' ')] + verified_song_tags,
                    'scenes': list(q['scenes']),
                    'bpm': est_bpm,
                }
                clf = classify_track(genres, None, meta)

                dur = float(s.get('lengthSeconds') or 0.0)
                record = {
                    'youtube_id': yt_vid,
                    'title': meta['title'],
                    'artist': meta['artist'],
                    'circle_or_label': source_type.upper(),
                    'source_type': source_type,
                    'thumbnail_url': s.get('thumbUrl') or f'https://i.ytimg.com/vi/{yt_vid}/hqdefault.jpg',
                    'duration_sec': dur,
                    'bpm': est_bpm,
                    'bpm_stability': 0.95,
                    'is_soflan': False,
                    'musical_key': (target_g['scales'][0] if target_g and target_g.get('scales') else ''),
                    'scale_mode': (target_g['scales'][0] if target_g and target_g.get('scales') else ''),
                    'rhythm_type': (target_g['rhythm_type'] if target_g else ''),
                    'primary_genre_id': clf['primary_genre_id'],
                    'x': clf['x'],
                    'y': clf['y'],
                    'progression_summary': (
                        f"{target_g['progressions'][0]['numerals']} ({target_g['progressions'][0]['name']})"
                        if target_g and target_g.get('progressions') else ''
                    ),
                    'scenes': clf['scenes'],
                    'genre_blend': clf['genre_blend'],
                    'drum_grid': target_g['drum_grid'] if target_g else {},
                    'chords_timeline': [],
                    'audio_features': {
                        'curated_genre_id': target_gid,
                        'curated_tag_votes': target_votes,
                        'vocal_type': clf['vocal_type'],
                        'is_vocal': clf['is_vocal'],
                        'vocal_prob': clf['vocal_prob'],
                    },
                    'analyzed_audio': False,
                }
                upsert_track(conn, record)
                inserted += 1
                added_here += 1

        print(f'[{q_idx}/{min(len(OPEN_DB_QUERIES), max_queries)}] {source_type} tag={tag_name!r} -> +{added_here} tracks', flush=True)
        time.sleep(0.12)

    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description='Collect Doujin & Rhythm-Game tracks from VocaDB/TouhouDB APIs')
    parser.add_argument('--per-tag', type=int, default=3, help='Tracks to import per genre tag (default: 3)')
    parser.add_argument('--max-queries', type=int, default=40)
    args = parser.parse_args()

    total = collect_from_open_dbs(per_tag=args.per_tag, max_queries=args.max_queries)
    print(f'\nDone! Imported/updated {total} verified Doujin/Rhythm-Game tracks into {DB_PATH}.')


if __name__ == '__main__':
    main()
