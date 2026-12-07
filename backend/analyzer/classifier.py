"""
Deep Audio Embedding + Supervised ML + Domain Transfer Classifier
(backend/analyzer/classifier.py).

Combines three calibrated evidence sources:
  1. Pretrained Discogs-EffNet ONNX 400-style neural activations mapped onto all 57 Rhythm-Game
     & Doujin subgenres (plus patch-to-patch `style_switch_rate` so crossover genres like
     Full Flavor / Dariacore only fire when actual multi-genre section switching exists!)
  2. Supervised `genre_head.pkl` (scikit-learn Calibrated Logistic/MLP + Cosine Prototype centroids
     trained on real 1,280-dim EffNet embeddings + rhythm/tempo descriptors in `data/rhythm_atlas.db`)
  3. Rhythm-Game DSP alignment (octave-corrected BPM affinity, 16-step drum cosine, scale mode)

Outputs ChordTube-inspired independent `affinity_pct` (0..100%, not forced to sum to 100%)
AND normalized map `score` weights, plus `confidence` and `low_confidence` (`⚠`) flags.
"""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .effnet import get_discogs_classes

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HEAD_MODEL_PATH = os.path.join(ROOT_DIR, 'data', 'models', 'rhythm_atlas_genre_head.pkl')

_HEAD_LOCK = threading.Lock()
_HEAD_CACHE: Optional[Dict[str, Any]] = None
_HEAD_MTIME: float = 0.0

# Semantic transfer weights from pretrained Discogs-400 neural classes -> 57 Rhythm-Game genres
DISCOGS_STYLE_MAP: Dict[str, List[Tuple[str, float]]] = {
    'j-core': [('Electronic---Happy Hardcore', 0.95), ('Electronic---Hardcore', 0.85), ('Electronic---Hands Up', 0.65), ('Pop---J-pop', 0.40)],
    'uk-hardcore': [('Electronic---Happy Hardcore', 1.00), ('Electronic---Hardcore', 0.80), ('Electronic---Hard Trance', 0.65), ('Electronic---Hands Up', 0.60)],
    'happy-hardcore': [('Electronic---Happy Hardcore', 1.15), ('Electronic---Eurodance', 0.55), ('Electronic---Hardcore', 0.60)],
    'makina': [('Electronic---Makina', 1.30), ('Electronic---Happy Hardcore', 0.70), ('Electronic---Hard Trance', 0.55)],
    'techcore': [('Electronic---Hardcore', 0.85), ('Electronic---Hard Techno', 0.75), ('Electronic---Tech Trance', 0.65), ('Electronic---Electro House', 0.50)],
    'frenchcore': [('Electronic---Hardcore', 1.00), ('Electronic---Gabber', 0.90), ('Electronic---Speedcore', 0.65)],
    'mainstream-hardcore': [('Electronic---Gabber', 1.25), ('Electronic---Hardcore', 1.00), ('Electronic---Industrial', 0.45)],
    'uptempo-hardcore': [('Electronic---Gabber', 1.05), ('Electronic---Speedcore', 0.95), ('Electronic---Hardcore', 0.90)],
    'speedcore': [('Electronic---Speedcore', 1.35), ('Electronic---Gabber', 0.80), ('Electronic---Breakcore', 0.60), ('Electronic---Noise', 0.45)],
    'extratone': [('Electronic---Speedcore', 1.25), ('Electronic---Noise', 0.90), ('Electronic---Power Electronics', 0.80), ('Rock---Noisecore', 0.65)],
    'eurobeat': [('Electronic---Eurobeat', 1.40), ('Electronic---Hi NRG', 0.95), ('Electronic---Italodance', 0.70), ('Electronic---Euro-Disco', 0.60)],
    'funkot': [('Electronic---Hard House', 0.90), ('Electronic---Happy Hardcore', 0.65), ('Electronic---Eurodance', 0.65), ('Electronic---Donk', 0.75)],

    'artcore': [('Electronic---Drum n Bass', 1.05), ('Electronic---Jungle', 0.75), ('Classical---Modern', 0.65), ('Electronic---Modern Classical', 0.75), ('Classical---Romantic', 0.50)],
    'liquid-dnb': [('Electronic---Drum n Bass', 1.25), ('Electronic---Jungle', 0.80), ('Electronic---Future Jazz', 0.45)],
    'neurofunk': [('Electronic---Drum n Bass', 1.15), ('Electronic---Halftime', 0.75), ('Electronic---Tech House', 0.35), ('Electronic---Dark Ambient', 0.35)],
    'breakcore': [('Electronic---Breakcore', 1.35), ('Electronic---Jungle', 0.85), ('Electronic---IDM', 0.55), ('Electronic---Glitch', 0.55)],
    'drumstep': [('Electronic---Drum n Bass', 0.90), ('Electronic---Dubstep', 0.95), ('Electronic---Halftime', 0.80)],
    'brostep': [('Electronic---Dubstep', 1.30), ('Electronic---Electro House', 0.55), ('Electronic---Grime', 0.50)],
    'colour-bass': [('Electronic---Dubstep', 1.05), ('Electronic---Glitch', 0.65), ('Electronic---Chiptune', 0.45), ('Electronic---Dance-pop', 0.40)],
    'full-flavor': [('Electronic---Breakbeat', 0.65), ('Electronic---Electro House', 0.60), ('Electronic---Drum n Bass', 0.50), ('Jazz---Jazz-Funk', 0.45)],
    'dariacore': [('Electronic---Breakcore', 0.85), ('Electronic---Speed Garage', 0.75), ('Electronic---Dance-pop', 0.65), ('Electronic---Glitch', 0.70)],
    'jersey-club': [('Electronic---Juke', 1.00), ('Electronic---Ghetto House', 0.95), ('Electronic---Bassline', 0.80), ('Hip Hop---Miami Bass', 0.75)],
    'uk-garage': [('Electronic---UK Garage', 1.30), ('Electronic---Speed Garage', 1.10), ('Electronic---Garage House', 0.80), ('Electronic---Bassline', 0.75)],

    'hi-tech-psytrance': [('Electronic---Psy-Trance', 1.20), ('Electronic---Goa Trance', 0.85), ('Electronic---Hard Trance', 0.55)],
    'full-on-psytrance': [('Electronic---Psy-Trance', 1.30), ('Electronic---Goa Trance', 1.05), ('Electronic---Trance', 0.55)],
    'uplifting-trance': [('Electronic---Trance', 1.25), ('Electronic---Progressive Trance', 0.95), ('Electronic---Hard Trance', 0.55)],
    'tech-trance': [('Electronic---Tech Trance', 1.30), ('Electronic---Hard Trance', 1.05), ('Electronic---Techno', 0.55)],
    'tech-dance': [('Electronic---Hard House', 1.00), ('Electronic---Tech Trance', 0.95), ('Electronic---Hard Techno', 0.65)],
    'schranz': [('Electronic---Schranz', 1.40), ('Electronic---Hard Techno', 1.15), ('Electronic---Techno', 0.75), ('Electronic---Industrial', 0.50)],
    'hardstyle': [('Electronic---Hardstyle', 1.40), ('Electronic---Jumpstyle', 0.90), ('Electronic---Hard Trance', 0.65)],

    'kawaii-future-bass': [('Electronic---Dance-pop', 0.75), ('Electronic---Chiptune', 0.60), ('Pop---Bubblegum', 0.75), ('Pop---J-pop', 0.55), ('Electronic---Synth-pop', 0.55)],
    'future-core': [('Electronic---Happy Hardcore', 0.75), ('Electronic---Dance-pop', 0.70), ('Pop---J-pop', 0.55), ('Electronic---Electro House', 0.55)],
    'denpa': [('Pop---Bubblegum', 1.15), ('Pop---Novelty', 1.10), ('Pop---Parody', 0.85), ('Electronic---Happy Hardcore', 0.75), ('Electronic---Chiptune', 0.70)],
    'chiptune': [('Electronic---Chiptune', 1.45), ('Electronic---Bleep', 0.85), ('Electronic---Synth-pop', 0.45)],
    'electro-swing': [('Jazz---Swing', 1.15), ('Jazz---Big Band', 0.85), ('Electronic---House', 0.65), ('Electronic---Electro', 0.55)],
    'shibuya-kei': [('Pop---Indie Pop', 0.80), ('Jazz---Bossa Nova', 0.85), ('Rock---Lounge', 0.80), ('Pop---J-pop', 0.55), ('Pop---Chanson', 0.45)],
    'city-pop': [('Pop---City Pop', 1.40), ('Electronic---Nu-Disco', 0.90), ('Electronic---Disco', 0.75), ('Electronic---Vaporwave', 0.65)],
    'synthwave': [('Electronic---Synthwave', 1.40), ('Electronic---Electro', 0.65), ('Electronic---Italo-Disco', 0.65), ('Electronic---Darkwave', 0.60)],
    'vocaloid-pop': [('Pop---J-pop', 1.00), ('Electronic---Synth-pop', 1.05), ('Electronic---Dance-pop', 0.95), ('Electronic---Electro', 0.55)],

    'renaissance-hardcore': [('Classical---Baroque', 1.10), ('Classical---Renaissance', 1.00), ('Electronic---Hardcore', 0.75), ('Electronic---Modern Classical', 0.75)],
    'gothic-hardcore': [('Rock---Gothic Metal', 0.85), ('Rock---Goth Rock', 0.70), ('Classical---Baroque', 0.75), ('Electronic---Darkwave', 0.75), ('Electronic---Hardcore', 0.65)],
    'orchestral-boss': [('Classical---Modern', 1.00), ('Stage & Screen---Score', 1.05), ('Classical---Romantic', 0.85), ('Electronic---Modern Classical', 0.80)],
    'symphonic-metal': [('Rock---Power Metal', 1.20), ('Rock---Symphonic Rock', 1.00), ('Rock---Speed Metal', 0.95), ('Rock---Heavy Metal', 0.75)],
    'oriental-core': [('Folk, World, & Country---Folk', 0.65), ('Electronic---Hardcore', 0.65), ('Rock---Folk Metal', 0.70), ('Stage & Screen---Theme', 0.55)],
    'celtic-doujin': [('Folk, World, & Country---Celtic', 1.35), ('Folk, World, & Country---Folk', 0.90), ('Folk, World, & Country---Nordic', 0.65)],
    'baroque-pop': [('Classical---Baroque', 0.95), ('Pop---Chanson', 0.65), ('Rock---Art Rock', 0.70), ('Pop---Indie Pop', 0.55)],

    'j-pop-rock': [('Pop---J-pop', 1.15), ('Rock---Pop Rock', 1.15), ('Rock---Alternative Rock', 1.05), ('Rock---Indie Rock', 1.00), ('Rock---Pop Punk', 1.00), ('Rock---Punk', 0.90), ('Rock---Power Pop', 0.95)],
    'vocaloid-rock': [('Rock---Punk', 1.00), ('Rock---Alternative Rock', 1.00), ('Rock---Pop Punk', 1.00), ('Rock---Indie Rock', 0.90), ('Rock---Math Rock', 0.80), ('Pop---J-pop', 0.85)],
    'math-rock': [('Rock---Math Rock', 1.40), ('Rock---Post-Hardcore', 0.85), ('Rock---Emo', 0.70), ('Rock---Indie Rock', 0.55)],
    'prog-djent': [('Rock---Progressive Metal', 1.30), ('Rock---Technical Death Metal', 0.75), ('Rock---Metalcore', 0.85), ('Rock---Prog Rock', 0.70)],
    'jazz-fusion': [('Jazz---Fusion', 1.35), ('Jazz---Jazz-Funk', 1.00), ('Jazz---Jazz-Rock', 0.95), ('Jazz---Contemporary Jazz', 0.65)],
    'ragtime-boss': [('Jazz---Ragtime', 1.35), ('Jazz---Big Band', 1.15), ('Jazz---Swing', 0.95), ('Jazz---Dixieland', 0.75)],

    'doujin-folktronica': [('Electronic---Downtempo', 0.75), ('Folk, World, & Country---Folk', 0.90), ('Electronic---IDM', 0.60), ('Electronic---Ambient', 0.50)],
    'art-pop': [('Rock---Art Rock', 0.95), ('Electronic---Experimental', 0.70), ('Pop---Indie Pop', 0.65), ('Classical---Contemporary', 0.60)],
    'post-rock': [('Rock---Post Rock', 1.35), ('Rock---Shoegaze', 1.25), ('Rock---Dream Pop', 0.85)],
    'idm-glitch': [('Electronic---IDM', 1.35), ('Electronic---Glitch', 1.25), ('Electronic---Experimental', 0.80), ('Electronic---Abstract', 0.65)],
    'witch-house': [('Electronic---Darkwave', 1.15), ('Electronic---Trap', 0.65) if False else ('Hip Hop---Trap', 0.65), ('Electronic---Dark Ambient', 0.85), ('Rock---Ethereal', 0.75)],
    'ambient-cinematic': [('Electronic---Ambient', 1.30), ('Electronic---Downtempo', 0.95), ('Electronic---New Age', 0.75), ('Stage & Screen---Score', 0.65)],
}


# Comprehensive Synth-Voice (Vocaloid / SynthV / CeVIO / UTAU / VOICEVOX / Voisona) & Human Vocalist dictionaries
SYNTH_VOCAL_KEYWORDS: List[str] = [
    'vocaloid', '보컬로이드', 'ボカロ', 'vocadb',
    '初音ミク', 'hatsune miku', 'miku', '하츠네 미쿠',
    '鏡音リン', '鏡音レン', 'kagamine', '카가미네',
    '巡音ルカ', 'megurine luka', '메구리네 루카',
    'meiko', 'kaito', 'gumi', 'megpoid', '神威がくぽ', 'gakupo',
    'ia -aria', 'feat. ia', 'feat.ia', '/ ia', 'v flower', 'v4 flower', 'flower', '플라워', '音街ウナ', 'otomachi una',
    '歌愛ユキ', 'kaai yuki', '結月ゆかり', 'yuzuki yukari', '紲星あかり', 'kizuna akari',
    '琴葉', 'kotonoha', '東北きりたん', 'ずんだもん', 'zundamon', '준단몬',
    '重音テト', 'kasane teto', 'teto', '카사네 테토', 'utau', '足立レイ', 'adachi rei',
    '可不', 'kafu', '카후', '星界', '裏命', '花隈千冬', 'chifuyu',
    'cevio', 'synthesizer v', 'synthv', 'synth v', 'voisona', '知声', 'chis-a',
    '雨衣', '蒼姫ラピス', 'aoki lapis', '阿久女イク', 'akume iku', 'gekiyaku', 'kazehiki',
    '夏色花梨', '小春六花', '京町セイカ', '弦巻マキ', '시유', 'seeu',
    'google text to speech', 'voicevox', 'neutrino', 'kikuo', 'きくお',
]

HUMAN_VOCAL_KEYWORDS: List[str] = [
    'cv:', 'cv：', 'cv.', 'feat.', 'ft.', 'vo.', 'vocal:', 'vocal by', 'sung by',
    '歌：', '歌:', '歌唱', '보컬', '우타이테', '歌い手', 'utaitedb',
    'ワールドダイスター', 'ユメステ', 'バンドリ', 'bang dream', 'アイドルマスター', 'ラブライブ',
    'ななひら', 'nanahira', 'あやぽんず', 'ビートまりお', 'reol', 'ado', 'suisei', '星街すいせい',
    'eili', 'shully', 'sennzai', '藍月なくる', '棗いつき', 'nayuta', 'めめめ',
    'momoko', 'yukacco', 'mameyudoufu', '豆湯豆腐', 'such', 'kuroa*',
]

INSTRUMENTAL_EXPLICIT_KEYWORDS: List[str] = [
    'instrumental', 'inst.', 'off vocal', 'off-vocal', 'karaoke', 'カラオケ', '인스트루멘탈',
]

SCENE_KEYWORDS: Dict[str, List[str]] = {
    'BMS/BOF': ['bof', 'bms', 'bofu', 'bofxv', 'bofnt', 'bofet', 'g2r'],
    'SDVX': ['sdvx', 'sound voltex', 'サウンドボルテックス', 'ボルテ', 'kac'],
    'IIDX': ['iidx', 'beatmania', 'bemani', '弐寺'],
    'Arcaea': ['arcaea', 'アーケア'],
    'maimai': ['maimai', 'マイマイ', '우유', '마이마이', 'ゲキ！チュウマイ'],
    'Chunithm': ['chunithm', 'チュウニズム', '츄니즘'],
    'DJMAX': ['djmax', '디제이맥스'],
    'EZ2ON': ['ez2on', 'ez2dj', '이지투온'],
    'Phigros': ['phigros', '피그로스'],
    'Deemo': ['deemo', 'cytus'],
    'Project Sekai': ['プロセカ', 'project sekai'],
    'Touhou': ['동방', '東方', 'touhou'],
    'Vocaloid': SYNTH_VOCAL_KEYWORDS,
    'M3': ['m3-', 'm3春', 'm3秋', 'c10', 'comiket', 'tano*c', 'diverse system', 'megarex'],
}


def detect_vocal_profile(
    meta_blob: str,
    source_type: str,
    af: Dict[str, Any],
    discogs_probs: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    """
    Determines whether a track is `vocal_synth` (Vocaloid/SynthV/CeVIO/UTAU),
    `vocal_human` (Seiyuu/Doujin vocalist/feat.), or `instrumental` using BOTH
    expanded voicebank/credit lexicons AND acoustic/EffNet vocal probability signals.
    """
    explicit_inst = any(kw in meta_blob for kw in INSTRUMENTAL_EXPLICIT_KEYWORDS)
    has_synth_kw = (source_type == 'vocadb') or any(kw in meta_blob for kw in SYNTH_VOCAL_KEYWORDS)
    has_human_kw = (source_type == 'utaitedb') or any(kw in meta_blob for kw in HUMAN_VOCAL_KEYWORDS)

    # Neural vocal evidence from Discogs-EffNet 400-style activations
    neural_vocal_mass = 0.0
    if discogs_probs:
        neural_vocal_mass = (
            1.40 * discogs_probs.get('Pop---J-pop', 0.0)
            + 1.40 * discogs_probs.get('Pop---K-pop', 0.0)
            + 1.50 * discogs_probs.get('Pop---Vocal', 0.0)
            + 1.30 * discogs_probs.get('Pop---Bubblegum', 0.0)
            + 1.15 * discogs_probs.get('Pop---Indie Pop', 0.0)
            + 1.10 * discogs_probs.get('Pop---Ballad', 0.0)
            + 1.00 * discogs_probs.get('Electronic---Dance-pop', 0.0)
            + 0.90 * discogs_probs.get('Electronic---Synth-pop', 0.0)
            + 0.85 * discogs_probs.get('Rock---Pop Punk', 0.0)
            + 0.85 * discogs_probs.get('Rock---Pop Rock', 0.0)
            + 0.75 * discogs_probs.get('Rock---Indie Rock', 0.0)
            + 0.90 * discogs_probs.get('Hip Hop---Pop Rap', 0.0)
            - 0.65 * discogs_probs.get('Hip Hop---Instrumental', 0.0)
        )

    # Acoustic formant (320..3400Hz harmonic focus) & syllable modulation (1.8..7.5Hz)
    formant_r = float(af.get('formant_harm_ratio', 0.0))
    mod_r = float(af.get('vocal_mod_ratio', 0.0))
    perc_r = float(af.get('perc_ratio', 0.42))
    acoustic_vocal = 0.0
    if formant_r > 0:
        acoustic_vocal = max(0.0, (formant_r - 0.48) * 1.6) + max(0.0, (mod_r - 0.24) * 1.4) - max(0.0, (perc_r - 0.55) * 0.6)

    score = min(0.75, neural_vocal_mass * 1.45) + min(0.45, acoustic_vocal)
    if has_synth_kw or has_human_kw:
        score = max(score, 0.82) + 0.14
    if explicit_inst:
        score = min(score, 0.12)

    vocal_prob = round(float(np.clip(score, 0.03, 0.99)), 2)
    if explicit_inst or vocal_prob < 0.40:
        vtype = 'instrumental'
    elif has_synth_kw:
        vtype = 'vocal_synth'
    elif has_human_kw:
        vtype = 'vocal_human'
    else:
        # Pure audio-detected vocal when title/artist didn't explicitly credit `feat.` or voicebank
        vtype = 'vocal_human'

    return {
        'vocal_type': vtype,          # 'vocal_synth' | 'vocal_human' | 'instrumental'
        'is_vocal': vtype != 'instrumental',
        'vocal_prob': vocal_prob,
        'neural_vocal_mass': round(max(0.0, neural_vocal_mass), 3),
    }


def _load_trained_head() -> Optional[Dict[str, Any]]:
    global _HEAD_CACHE, _HEAD_MTIME
    if not os.path.isfile(HEAD_MODEL_PATH):
        return None
    mtime = os.path.getmtime(HEAD_MODEL_PATH)
    if _HEAD_CACHE is not None and mtime == _HEAD_MTIME:
        return _HEAD_CACHE
    with _HEAD_LOCK:
        if _HEAD_CACHE is not None and mtime == _HEAD_MTIME:
            return _HEAD_CACHE
        try:
            with open(HEAD_MODEL_PATH, 'rb') as f:
                _HEAD_CACHE = pickle.load(f)
                _HEAD_MTIME = mtime
        except Exception:
            _HEAD_CACHE = None
    return _HEAD_CACHE


def build_ml_feature_vector(audio_features: Dict[str, Any], bpm: float) -> Optional[np.ndarray]:
    """Builds the 1,290-dim hybrid vector used by the supervised sklearn genre head."""
    emb = audio_features.get('effnet_emb')
    if not emb or len(emb) != 1280:
        return None
    emb_arr = np.array(emb, dtype=np.float32)
    rs = audio_features.get('rhythm_scores') or {}
    aux = np.array([
        (bpm - 155.0) / 50.0,
        float(audio_features.get('perc_ratio', 0.4)),
        float(audio_features.get('sub_bass_ratio', 0.25)),
        float(audio_features.get('high_bright_ratio', 0.15)),
        float(audio_features.get('crest_factor', 5.0)) / 10.0,
        float(audio_features.get('style_switch_rate', 0.12)) * 3.0,
        float(rs.get('four_on_floor', 0.0)),
        float(rs.get('breakbeat', 0.0)),
        float(rs.get('distorted_kick', 0.0)),
        float(rs.get('halftime_bass', 0.0)),
    ], dtype=np.float32)
    return np.concatenate([emb_arr, aux * 0.18])


def detect_scenes_from_metadata(meta_text: str) -> List[str]:
    low = meta_text.lower()
    found: List[str] = []
    for scene, kws in SCENE_KEYWORDS.items():
        if any(kw in low for kw in kws):
            found.append(scene)
    return found


def _grid_vector(drum_grid: Dict[str, List[int]]) -> np.ndarray:
    parts = []
    for k in ('kick', 'snare', 'hat', 'bass'):
        arr = drum_grid.get(k) or [0] * 16
        parts.extend(arr[:16] if len(arr) >= 16 else (arr + [0] * (16 - len(arr))))
    v = np.array(parts, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else v


def _bpm_affinity(bpm: float, g_min: int, g_max: int, g_typ: int) -> float:
    if bpm <= 0:
        return 0.5

    def _eval(b: float) -> float:
        if g_min <= b <= g_max:
            span = max(10.0, 0.5 * (g_max - g_min))
            return 1.0 - 0.18 * min(1.0, abs(b - g_typ) / span)
        dist = (g_min - b) if b < g_min else (b - g_max)
        return math.exp(-(dist ** 2) / (2.0 * (17.0 ** 2)))

    direct = _eval(bpm)
    half_or_double = 0.58 * max(_eval(bpm * 2.0), _eval(bpm * 0.5))
    return max(direct, half_or_double)


def _deterministic_jitter(youtube_id: str, radius: float = 3.8) -> Tuple[float, float]:
    h = hashlib.sha256(youtube_id.encode('utf-8')).digest()
    angle = (int.from_bytes(h[:4], 'big') / 0xFFFFFFFF) * (2.0 * math.pi)
    r = radius * (0.35 + 0.65 * (int.from_bytes(h[4:8], 'big') / 0xFFFFFFFF))
    return (r * math.cos(angle), r * math.sin(angle))


def _reconstruct_discogs_probs(dsp_result: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    if not dsp_result:
        return None
    classes = get_discogs_classes()
    if not classes:
        return None
    eff_raw = dsp_result.get('_effnet_raw')
    if eff_raw and eff_raw.get('discogs400_probs') is not None:
        probs = eff_raw['discogs400_probs']
        return {classes[i]: float(probs[i]) for i in range(min(len(classes), len(probs)))}
    af = dsp_result.get('audio_features') or {}
    sparse = af.get('discogs400_top_idx')
    if sparse:
        return {classes[int(idx)]: float(val) for idx, val in sparse if int(idx) < len(classes)}
    return None


def classify_track(
    genres: Sequence[Dict[str, Any]],
    dsp_result: Optional[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Scores a track against all 57 genres using Deep EffNet ONNX + Trained ML Head + DSP + Tags.
    """
    title = str(metadata.get('title') or '')
    artist = str(metadata.get('artist') or '')
    uploader = str(metadata.get('uploader') or '')
    tags = metadata.get('tags') or []
    desc = str(metadata.get('description') or '')
    explicit_tags = [str(t).lower() for t in (metadata.get('explicit_genre_tags') or [])]

    meta_blob = ' '.join([title, artist, uploader, ' '.join(str(t) for t in tags), desc]).lower()
    scenes = detect_scenes_from_metadata(meta_blob)
    if metadata.get('scenes'):
        for s in metadata['scenes']:
            if s not in scenes:
                scenes.append(s)

    has_dsp = dsp_result is not None and float(dsp_result.get('bpm') or 0) > 0
    bpm = float((dsp_result or {}).get('bpm') or metadata.get('bpm') or 0.0)
    rhythm_type = str((dsp_result or {}).get('rhythm_type') or '')
    scale_mode = str((dsp_result or {}).get('scale_mode') or '')
    is_soflan = bool((dsp_result or {}).get('is_soflan'))
    af = (dsp_result or {}).get('audio_features') or {}
    rhythm_scores = af.get('rhythm_scores') or {}
    style_switch_rate = float(af.get('style_switch_rate', 0.12))
    track_grid_vec = _grid_vector((dsp_result or {}).get('drum_grid') or {}) if has_dsp else None

    discogs_probs = _reconstruct_discogs_probs(dsp_result)

    # Query trained supervised ML head (`rhythm_atlas_genre_head.pkl`) if available
    ml_probs_by_genre: Dict[str, float] = {}
    proto_sim_by_genre: Dict[str, float] = {}
    trained_head = _load_trained_head()
    if has_dsp and trained_head is not None:
        feat_vec = build_ml_feature_vector(af, bpm)
        if feat_vec is not None:
            clf = trained_head.get('clf')
            classes_ml = trained_head.get('classes') or []
            if clf is not None and len(classes_ml) > 0:
                try:
                    p_vec = clf.predict_proba(feat_vec.reshape(1, -1))[0]
                    for gid_c, pv in zip(classes_ml, p_vec):
                        ml_probs_by_genre[str(gid_c)] = float(pv)
                except Exception:
                    pass
            centroids: Dict[str, np.ndarray] = trained_head.get('centroids') or {}
            emb_only = feat_vec[:1280]
            emb_only = emb_only / (np.linalg.norm(emb_only) + 1e-8)
            for gid_c, cent in centroids.items():
                proto_sim_by_genre[gid_c] = max(0.0, float(np.dot(emb_only, cent)))

    raw_scores: List[Tuple[Dict[str, Any], float, Dict[str, float]]] = []

    source_type = str(metadata.get('source_type') or '')
    vocal_info = detect_vocal_profile(meta_blob, source_type, af, discogs_probs)
    is_vocal = vocal_info['is_vocal']
    is_vocaloid_entity = (vocal_info['vocal_type'] == 'vocal_synth') or ('Vocaloid' in scenes)
    if vocal_info['vocal_type'] == 'vocal_synth' and 'Vocaloid' not in scenes:
        scenes.append('Vocaloid')

    # Measure acoustic/neural sub-families to disambiguate Hardcore / Breakcore / Electropop / Band Rock
    rock_band_mass = 0.0
    denpa_hyper_mass = 0.0
    hardcore_rave_mass = 0.0
    electro_house_pop_mass = 0.0
    breakcore_amen_mass = 0.0
    dnb_jungle_mass = 0.0
    dubstep_wobble_mass = 0.0

    if discogs_probs:
        rock_band_mass = sum(
            discogs_probs.get(k, 0.0)
            for k in (
                'Rock---Punk', 'Rock---Alternative Rock', 'Rock---Indie Rock',
                'Rock---Pop Punk', 'Rock---Pop Rock', 'Rock---Power Pop', 'Rock---Math Rock',
            )
        )
        denpa_hyper_mass = sum(
            discogs_probs.get(k, 0.0)
            for k in (
                'Pop---Bubblegum', 'Pop---Novelty', 'Pop---Parody',
                'Electronic---Happy Hardcore', 'Electronic---Chiptune',
            )
        )
        hardcore_rave_mass = sum(
            discogs_probs.get(k, 0.0)
            for k in (
                'Electronic---Hardcore', 'Electronic---Speedcore', 'Electronic---Gabber',
                'Electronic---Happy Hardcore', 'Electronic---Hard Techno', 'Electronic---Hardstyle',
                'Electronic---Hard Trance', 'Electronic---Makina',
            )
        )
        electro_house_pop_mass = sum(
            discogs_probs.get(k, 0.0)
            for k in (
                'Electronic---House', 'Electronic---Electro House', 'Electronic---Electro',
                'Electronic---Dance-pop', 'Electronic---Synth-pop', 'Electronic---Techno',
            )
        )
        breakcore_amen_mass = discogs_probs.get('Electronic---Breakcore', 0.0) + 0.6 * discogs_probs.get('Electronic---IDM', 0.0)
        dnb_jungle_mass = discogs_probs.get('Electronic---Drum n Bass', 0.0) + discogs_probs.get('Electronic---Jungle', 0.0)
        dubstep_wobble_mass = discogs_probs.get('Electronic---Dubstep', 0.0) + 0.6 * discogs_probs.get('Electronic---Grime', 0.0)

    for g in genres:
        gid = g['id']
        s_neural = 0.0
        s_ml = 0.0
        s_dsp = 0.0
        s_tag = 0.0

        # 1. Pretrained Discogs-EffNet Neural Transfer Score (weight up to ~3.4)
        if discogs_probs:
            mapped = DISCOGS_STYLE_MAP.get(gid) or []
            if mapped:
                # Top-3 weighted activation sum so multi-faceted band pop-rock (`J-pop` + `Punk` + `Alternative Rock`) accumulates full evidence
                contribs = sorted([discogs_probs.get(st, 0.0) * w for st, w in mapped], reverse=True)
                top_act = (
                    contribs[0]
                    + 0.55 * (contribs[1] if len(contribs) > 1 else 0.0)
                    + 0.35 * (contribs[2] if len(contribs) > 2 else 0.0)
                )
                s_neural = 3.2 * math.sqrt(max(0.0, min(1.35, top_act)))

            # Guard 1: Full Flavor / Dariacore require extreme multi-section style switching (>= 0.25)
            if gid in ('full-flavor', 'dariacore'):
                if style_switch_rate >= 0.25:
                    s_neural += 0.95 * min(1.0, (style_switch_rate - 0.22) * 5.0)
                else:
                    s_neural *= 0.35

            # Guard 2: Guitar Band Rock vs Denpa / DnB / Hardcore disambiguation!
            if rock_band_mass >= 0.22:
                if gid == 'j-pop-rock':
                    s_neural += 0.95 + (0.35 if not is_vocaloid_entity else 0.0)
                elif gid == 'vocaloid-rock':
                    s_neural += 0.85 + (0.45 if is_vocaloid_entity else -0.15)
                elif gid == 'denpa' and denpa_hyper_mass < 0.16:
                    s_neural *= 0.35
                elif gid in ('liquid-dnb', 'neurofunk', 'drumstep', 'gothic-hardcore', 'frenchcore', 'speedcore') and rock_band_mass > 0.28:
                    s_neural *= 0.55

            # Guard 3: Rhythm-Game Hardcore/J-Core/Artcore vs Breakcore false-positives!
            # Discogs-EffNet activates `Breakcore` on almost any fast 170-210 BPM rhythm-game synth lead or drum fill.
            # Require `Breakcore` to dominate `Hardcore` + `Happy Hardcore` + `Speedcore` OR have real Amen breakbeat syncopation.
            if gid == 'breakcore':
                brk_raw = discogs_probs.get('Electronic---Breakcore', 0.0)
                hc_raw = discogs_probs.get('Electronic---Hardcore', 0.0) + discogs_probs.get('Electronic---Happy Hardcore', 0.0)
                spd_raw = discogs_probs.get('Electronic---Speedcore', 0.0)
                if hc_raw + spd_raw > brk_raw * 1.15 and float(rhythm_scores.get('breakbeat', 0.0)) < 0.55:
                    s_neural *= 0.56
            elif gid in ('j-core', 'uk-hardcore', 'happy-hardcore') and hardcore_rave_mass >= 0.38:
                # Boost authentic Euphoric / J-Core / UK Hardcore when Happy Hardcore + Hardcore fire together
                hh_raw = discogs_probs.get('Electronic---Happy Hardcore', 0.0)
                hc_raw = discogs_probs.get('Electronic---Hardcore', 0.0)
                if hh_raw >= 0.14 and hc_raw >= 0.18:
                    s_neural += 0.78
            elif gid in ('speedcore', 'uptempo-hardcore', 'frenchcore') and discogs_probs.get('Electronic---Speedcore', 0.0) >= 0.30:
                s_neural += 0.72
            elif gid == 'artcore':
                # Artcore = fast DnB/Breakbeat + melodic/classical/harmonic richness (low sub-bass mud, active harmonic flux)
                if (dnb_jungle_mass >= 0.28 or breakcore_amen_mass >= 0.28) and float(af.get('harmonic_flux', 0.0)) >= 0.30 and float(af.get('sub_bass_ratio', 0.25)) < 0.16:
                    s_neural += 0.75

            # Guard 4: Vocal Electropop / Vocaloid Rock vs Instrumental Brostep / Drumstep
            # Fast J-Pop / Vocaloid Rock & EDM (155-185 BPM, low sub-bass < 0.12) often fools western Drumstep/DnB detectors!
            if is_vocal:
                sub_r = float(af.get('sub_bass_ratio', 0.20))
                if gid == 'vocaloid-pop' and (electro_house_pop_mass >= 0.22 or (is_vocaloid_entity and dubstep_wobble_mass < 0.16 and dnb_jungle_mass < 0.25)):
                    s_neural += 0.98 + (0.35 if electro_house_pop_mass >= 0.40 else 0.0)
                elif gid == 'vocaloid-rock' and is_vocaloid_entity and bpm >= 162 and dnb_jungle_mass < 0.28 and hardcore_rave_mass < 0.28:
                    s_neural += 1.15
                elif gid in ('brostep', 'drumstep') and (sub_r < 0.115 or dubstep_wobble_mass < 0.15):
                    s_neural *= 0.42  # Genuine Brostep/Drumstep has heavy sub-bass (>0.13) and real Dubstep wobble!

        # 2. Supervised Rhythm-Atlas ML Head + Learned Audio Prototype Cosine
        # Scale gently (0.22..0.55) so small-N noisy labels never overpower 4M-track EffNet neural evidence!
        if trained_head is not None and (gid in ml_probs_by_genre or gid in proto_sim_by_genre):
            cov_scale = min(0.55, max(0.18, float(trained_head.get('n_genres_covered', 12)) / 58.0))
            p_sup = ml_probs_by_genre.get(gid, 0.0)
            p_cos = proto_sim_by_genre.get(gid, 0.0)
            cos_boost = max(0.0, (p_cos - 0.68) / 0.25)
            s_ml = cov_scale * (1.45 * math.sqrt(max(0.0, p_sup)) + 0.75 * min(1.0, cos_boost))
            if gid == 'denpa' and rock_band_mass >= 0.25 and denpa_hyper_mass < 0.16:
                s_ml *= 0.20

        # 3. Rhythm-Game DSP Alignment (BPM, 16-step drum pattern, scale/soflan)
        if has_dsp:
            bpm_aff = _bpm_affinity(bpm, g['bpm_min'], g['bpm_max'], g['bpm_typical'])
            s_dsp += 1.65 * bpm_aff

            g_rt = g['rhythm_type']
            # Fix: if EffNet strongly detects live rock guitars/drums (`rock_band_mass >= 0.24`),
            # treat fast 2-beat rock kicks as `syncopated_rock` rather than gabber `distorted_kick`!
            effective_rt = 'syncopated_rock' if (rhythm_type == 'distorted_kick' and rock_band_mass >= 0.24) else rhythm_type
            if g_rt == effective_rt:
                s_dsp += 0.85
            elif g_rt in rhythm_scores:
                s_dsp += 0.38 * max(0.0, min(1.4, float(rhythm_scores[g_rt])))

            if track_grid_vec is not None and np.linalg.norm(track_grid_vec) > 0:
                g_vec = _grid_vector(g['drum_grid'])
                s_dsp += 0.55 * float(np.dot(track_grid_vec, g_vec))

            if scale_mode and scale_mode in g['scales']:
                s_dsp += 0.45
            if is_soflan and ('변박' in g['time_sig'] or '복합' in g['time_sig']):
                s_dsp += 0.55
            if gid == 'full-flavor' and not is_soflan and style_switch_rate < 0.24:
                s_dsp -= 0.95
            if gid in ('vocaloid-rock', 'j-pop-rock') and is_vocal and bpm >= 162 and rhythm_type == 'halftime_bass' and float(af.get('sub_bass_ratio', 0.2)) < 0.10:
                # Fast J-Rock/Vocaloid Rock snare half-time chorus should still match syncopated_rock
                s_dsp += 0.65
        else:
            if bpm > 0:
                s_dsp += 1.35 * _bpm_affinity(bpm, g['bpm_min'], g['bpm_max'], g['bpm_typical'])

        # 4. Metadata / Explicit Open-DB Tag Prior
        # CRITICAL FIX: When real audio DSP + EffNet neural analysis is present (`has_dsp`),
        # weak/noisy Open-DB tags must NEVER override completely contradictory audio!
        aliases = [
            gid.replace('-', ' '),
            g['name'].lower(),
            g['name_ko'].lower(),
            g['name_ja'].lower(),
            g.get('open_db_tag', '').lower(),
        ]
        aliases = [a for a in aliases if len(a) >= 3]
        if any(a in explicit_tags or any(a in et for et in explicit_tags) for a in aliases):
            if has_dsp:
                # Only grant full tag prior if audio has at least minimal plausibility (`s_neural >= 0.45` or `s_dsp >= 1.8`)
                s_tag = 0.85 if (s_neural >= 0.55 or s_dsp >= 2.1) else 0.25
            else:
                s_tag = 3.20
        elif any(a in meta_blob for a in aliases):
            s_tag = 0.95 if has_dsp else 1.35

        total = max(0.02, s_neural + s_ml + s_dsp + s_tag)
        raw_scores.append((g, total, {'neural': s_neural, 'ml': s_ml, 'dsp': s_dsp, 'tag': s_tag}))

    raw_scores.sort(key=lambda item: item[1], reverse=True)
    top5 = raw_scores[:5]

    # Compute ChordTube-style INDEPENDENT genre affinity % (0..100%, does NOT have to sum to 100%)
    max_expected = 6.2 if has_dsp else 4.6
    top_total = top5[0][1]
    second_total = top5[1][1] if len(top5) > 1 else 0.0

    # Overall classification confidence & low-precision warning flag (`⚠` like ChordTube)
    margin = (top_total - second_total) / max(top_total, 1.0)
    abs_strength = min(1.0, top_total / max_expected)
    confidence = round(float(np.clip(0.62 * abs_strength + 0.75 * margin, 0.15, 0.99)), 2)
    low_confidence = bool((not has_dsp) or top_total < 3.35 or confidence < 0.46)

    # Normalized weights over Top-4 for 2D map coordinate projection
    vals = np.array([item[1] for item in top5[:4]], dtype=np.float64)
    vals = np.exp((vals - np.max(vals)) * 1.35)
    map_weights = vals / np.sum(vals)

    blend = []
    wx = 0.0
    wy = 0.0
    for idx, (g, tot, parts) in enumerate(top5[:4]):
        w_map = float(map_weights[idx])
        # Independent affinity %: calibrated logistic curve over raw evidence score
        indep_pct = int(round(100.0 * (1.0 - math.exp(-0.46 * tot))))
        indep_pct = max(8, min(99, indep_pct))
        blend.append({
            'genre_id': g['id'],
            'name': g['name'],
            'name_ko': g['name_ko'],
            'color': g['color'],
            'score': round(w_map, 3),
            'affinity_pct': indep_pct,
            'low_precision': bool(indep_pct < 55 or (idx > 0 and parts['neural'] + parts['ml'] < 0.45 and has_dsp)),
        })
        wx += float(g['x']) * w_map
        wy += float(g['y']) * w_map

    diff = round(1.0 - sum(b['score'] for b in blend), 3)
    blend[0]['score'] = round(blend[0]['score'] + diff, 3)

    jx, jy = _deterministic_jitter(str(metadata.get('youtube_id') or title))
    final_x = max(-96.0, min(96.0, wx + jx))
    final_y = max(-96.0, min(96.0, wy + jy))

    return {
        'primary_genre_id': blend[0]['genre_id'],
        'genre_blend': blend,
        'confidence': confidence,
        'low_confidence': low_confidence,
        'vocal_type': vocal_info['vocal_type'],
        'is_vocal': vocal_info['is_vocal'],
        'vocal_prob': vocal_info['vocal_prob'],
        'model_source': (
            'effnet-onnx+sklearn-head' if (discogs_probs and trained_head)
            else ('effnet-onnx+dsp' if discogs_probs else 'tag-prior')
        ),
        'x': round(final_x, 2),
        'y': round(final_y, 2),
        'scenes': scenes,
    }
