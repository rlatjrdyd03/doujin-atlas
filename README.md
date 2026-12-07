# Doujin Atlas (동인 아틀라스)

음악게임(`BEMANI / IIDX`, `SOUND VOLTEX`, `Arcaea`, `maimai / Chunithm`, `DJMAX / EZ2ON`, `BMS / BOF`) 및 동인음악(`M3`, `Hardcore TANO*C`, `보컬로이드 / SynthV / CeVIO`, `동방 프로젝트`)에 특화된 **인터랙티브 2D 장르 지형도 & AI 음향·코드·리듬 분석 플랫폼**입니다.

## 주요 기능

- **58개 리듬게임·동인 세부 장르 2D 지형도:** 7개 권역(`Hardcore & Rave`, `Breakbeat & Bass`, `Trance, Techno & Psy`, `Kawaii, Future & Pop`, `Gothic, Classical & Symphonic`, `Rock, Metal & Fusion`, `M3 Vocal & Experimental`)의 BPM 대역, 인접 장르 네트워크, 구분 포인트를 시각화합니다.
- **WebAudio 신스 미리듣기:** 장르·트랙별 16스텝 드럼·베이스 패턴 시퀀서와 대표 코드 진행(`왕도진행`, `마루사 진행`, `코무로 진행`, `애올리안 단조 진행` 등)을 브라우저에서 즉시 소리로 비교할 수 있습니다.
- **딥러닝 오디오 임베딩 + 능동 재학습 (`Discogs-EffNet` ONNX + `scikit-learn`):** YouTube 곡 또는 재생목록 URL을 넣으면 임시 오디오에서 1,280차원 음색 임베딩과 보컬 유무(`🤖 합성보컬` / `🎤 사람보컬` / `🎹 연주곡`), 독립 장르 적합도(%)를 산출하고 원본 오디오는 즉시 삭제합니다. 웹 UI에서 `✓ 정답 지정·재학습`으로 분류기를 실시간 고도화할 수 있습니다.
- **실시간 YouTube 동기화 Viterbi 코드 채보 & 인라인 교정:** 저음 베이스와 중음 화음을 분리하고 Viterbi HMM으로 반마디·분수 코드·로마숫자 도수를 추출해 영상 재생 위치와 동기화하며, `✎ 코드 교정` 및 상단 `코드 진행으로 찾기` 역검색을 지원합니다.

## 빠른 실행

```powershell
git clone https://github.com/rlatjrdyd03/doujin-atlas.git
cd doujin-atlas

pip install -r requirements.txt

# 1. 웹 서버 실행 (http://127.0.0.1:8787)
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8787

# 2. (선택) CLI로 YouTube 단건 / 재생목록 대량 분석 및 특정 장르 지도학습
python tools/ingest_youtube_batch.py --url "https://www.youtube.com/watch?v=..."
python tools/ingest_youtube_batch.py --playlist "https://www.youtube.com/playlist?list=..." --limit 20 --genre artcore

# 3. (선택) 58개 전 장르 교과서 코퍼스 확장 및 분류 헤드 재학습
python tools/build_textbook_corpus.py --per-genre 2 --workers 4
python tools/train_genre_head.py
```
