"""
Batch YouTube Playlist / URL / DB-Upgrade DSP Analyzer (tools/ingest_youtube_batch.py).

Usage examples:
  # Analyze a single YouTube video or full playlist URL:
  python tools/ingest_youtube_batch.py --url "https://www.youtube.com/watch?v=..."
  python tools/ingest_youtube_batch.py --playlist "https://www.youtube.com/playlist?list=..." --limit 15

  # Run full DSP audio analysis (BPM, 16-step drums, bar-by-bar chords) on N unanalyzed Open-DB tracks:
  python tools/ingest_youtube_batch.py --upgrade-db 5
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.analyzer.youtube import extract_playlist_entries
from backend.database import DB_PATH, db_session
from backend.pipeline import analyze_and_store_youtube
from backend.seed_data import seed_all_genres


def main() -> None:
    parser = argparse.ArgumentParser(description='Rhythm Atlas Batch YouTube DSP Analyzer')
    parser.add_argument('--url', action='append', default=[], help='YouTube video URL(s) to analyze')
    parser.add_argument('--playlist', type=str, default=None, help='YouTube playlist URL to batch-analyze')
    parser.add_argument('--limit', type=int, default=10, help='Max videos to process from playlist (default: 10)')
    parser.add_argument('--genre', type=str, default=None, help='Optional ground-truth genre_id (e.g. artcore, j-pop-rock) for supervised training')
    parser.add_argument('--upgrade-db', type=int, default=0, help='Upgrade N unanalyzed tracks in SQLite with full audio DSP')
    parser.add_argument('--force', action='store_true', help='Force re-analysis even if already analyzed')
    args = parser.parse_args()

    seed_all_genres(DB_PATH)
    targets = list(args.url)

    if args.playlist:
        print(f'Extracting up to {args.limit} entries from playlist...', flush=True)
        entries = extract_playlist_entries(args.playlist, limit=args.limit)
        for e in entries:
            targets.append(e['youtube_id'])

    if args.upgrade_db > 0:
        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                'SELECT youtube_id, title, artist, circle_or_label, source_type FROM tracks WHERE analyzed_audio = 0 LIMIT ?',
                (args.upgrade_db,),
            ).fetchall()
        for r in rows:
            print(f"\n[UPGRADE] {r['title']} ({r['youtube_id']})...", flush=True)
            try:
                res = analyze_and_store_youtube(
                    r['youtube_id'],
                    force_reanalyze=True,
                    extra_meta={
                        'clean_title': r['title'],
                        'clean_artist': r['artist'],
                        'circle_or_label': r['circle_or_label'],
                        'source_type': r['source_type'],
                    },
                    on_progress=lambda st, pct, msg: print(f'  [{pct:3d}%] {msg}', flush=True),
                )
                print(
                    f"  -> OK: BPM={res['bpm']} | Key={res['musical_key']} | "
                    f"Primary={res['primary_genre_id']} | Chords={len(res.get('chords_timeline', []))} bars",
                    flush=True,
                )
            except Exception as exc:
                print(f'  -> SKIP ({exc})', flush=True)

    for idx, u in enumerate(targets, 1):
        print(f'\n[{idx}/{len(targets)}] Analyzing {u}...', flush=True)
        try:
            res = analyze_and_store_youtube(
                u,
                force_reanalyze=args.force,
                on_progress=lambda st, pct, msg: print(f'  [{pct:3d}%] {msg}', flush=True),
            )
            if args.genre:
                from backend.app import _stamp_verified_genre
                _stamp_verified_genre(res['id'], args.genre)
            print(
                f"  -> DONE: {res['title']} | BPM={res['bpm']} | Key={res['musical_key']} | "
                f"Genre={args.genre or res['primary_genre_id']} | Chords={len(res.get('chords_timeline', []))} bars",
                flush=True,
            )
        except Exception as exc:
            print(f'  -> ERROR: {exc}', flush=True)

    if args.genre and targets:
        print(f'\nRetraining ML classifier head with new `{args.genre}` ground-truth audio...', flush=True)
        from tools.train_genre_head import train_and_evaluate
        train_and_evaluate(DB_PATH, refresh_tracks=True)


if __name__ == '__main__':
    main()
