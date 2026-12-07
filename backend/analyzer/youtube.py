"""
Ephemeral YouTube Audio & Metadata Extractor (backend/analyzer/youtube.py).

Downloads audio into a temporary directory, converts to 22,050 Hz mono WAV via
bundled `imageio-ffmpeg`, yields path + metadata for DSP analysis, and immediately
deletes all audio files upon exit.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional, Tuple

import imageio_ffmpeg
import yt_dlp

YT_ID_RE = re.compile(
    r'(?:youtube\.com/(?:watch\?.*?v=|embed/|shorts/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})'
)


def extract_youtube_id(url_or_id: str) -> Optional[str]:
    s = url_or_id.strip()
    if re.fullmatch(r'[A-Za-z0-9_-]{11}', s):
        return s
    m = YT_ID_RE.search(s)
    return m.group(1) if m else None


def get_ffmpeg_path() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


@contextmanager
def fetch_ephemeral_youtube_wav(
    url_or_id: str,
    sample_rate: int = 22050,
    max_duration_sec: int = 210,
) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
    """
    Context manager that downloads a YouTube video's audio stream into an isolated
    temp directory, converts up to `max_duration_sec` to mono WAV, and guarantees
    deletion of all temporary audio files when the `with` block exits.
    """
    vid = extract_youtube_id(url_or_id)
    target_url = f'https://www.youtube.com/watch?v={vid}' if vid else url_or_id.strip()
    ffmpeg_exe = get_ffmpeg_path()

    with tempfile.TemporaryDirectory(prefix='rhythm_atlas_') as tmpdir:
        out_tmpl = os.path.join(tmpdir, 'raw_audio.%(ext)s')
        ydl_opts: Dict[str, Any] = {
            'format': 'bestaudio[abr<=160]/bestaudio/best',
            'outtmpl': out_tmpl,
            'noplaylist': True,
            'quiet': True,
            'no_warnings': True,
            'nocheckcertificate': True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(target_url, download=True)

        if not info:
            raise RuntimeError('Failed to extract YouTube metadata/audio')

        actual_vid = info.get('id') or vid or ''
        downloaded_files = [
            os.path.join(tmpdir, fn)
            for fn in os.listdir(tmpdir)
            if fn.startswith('raw_audio.')
        ]
        if not downloaded_files:
            raise RuntimeError('Audio stream download produced no file')

        raw_path = downloaded_files[0]
        wav_path = os.path.join(tmpdir, 'decoded.wav')

        cmd = [
            ffmpeg_exe,
            '-y',
            '-i', raw_path,
            '-vn',
            '-ac', '1',
            '-ar', str(sample_rate),
            '-t', str(max_duration_sec),
            '-f', 'wav',
            wav_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(wav_path):
            raise RuntimeError(f'ffmpeg decode failed: {proc.stderr[-300:]}')

        # Remove raw compressed file immediately
        try:
            os.remove(raw_path)
        except OSError:
            pass

        meta = {
            'youtube_id': actual_vid,
            'title': info.get('title') or actual_vid,
            'artist': info.get('artist') or info.get('creator') or info.get('uploader') or 'Unknown',
            'uploader': info.get('uploader') or info.get('channel') or '',
            'description': (info.get('description') or '')[:1500],
            'tags': info.get('tags') or [],
            'duration_sec': float(info.get('duration') or 0.0),
            'thumbnail_url': info.get('thumbnail') or f'https://i.ytimg.com/vi/{actual_vid}/hqdefault.jpg',
        }
        yield wav_path, meta


def extract_playlist_entries(playlist_url: str, limit: int = 30) -> List[Dict[str, str]]:
    """Extracts flat video entries from a YouTube playlist or channel URL without downloading audio."""
    ydl_opts: Dict[str, Any] = {
        'extract_flat': 'in_playlist',
        'playlistend': limit,
        'quiet': True,
        'no_warnings': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)
    if not info:
        return []
    entries = info.get('entries') or [info]
    out: List[Dict[str, str]] = []
    for e in entries:
        if not e:
            continue
        vid = e.get('id') or extract_youtube_id(e.get('url', ''))
        if vid and len(vid) == 11:
            out.append({
                'youtube_id': vid,
                'title': e.get('title') or vid,
                'uploader': e.get('uploader') or e.get('channel') or '',
            })
    return out
