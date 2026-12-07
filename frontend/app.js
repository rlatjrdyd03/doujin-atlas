/* Rhythm Atlas — Interactive 2D Genre Map, WebAudio Preview Synth & YouTube Chord Sync */
(() => {
  'use strict';

  const state = {
    genres: [],
    genreMap: new Map(),
    tracks: [],
    clusters: [],
    selectedGenreId: null,
    selectedTrack: null,
    hoveredItem: null,
    filters: {
      q: '',
      cluster: 'all',
      rhythm: 'all',
      scene: 'all',
      bpm: 'all',
      vocal: 'all',
      prog: 'all',
    },
    chordEditMode: false,
    showTracks: true,
    showEdges: true,
    cam: { x: 0, y: 0, zoom: 1.0, targetX: 0, targetY: 0, targetZoom: 1.0, animating: false },
  };

  // ==================== WEBAUDIO SYNTH (DRUM SEQUENCER & CHORD PLAYER) ====================
  let audioCtx = null;
  let seqTimer = null;
  let seqStep = 0;

  function ensureAudio() {
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new Ctx();
    }
    if (audioCtx.state === 'suspended') audioCtx.resume();
    return audioCtx;
  }

  function stopSequencer() {
    if (seqTimer) {
      clearInterval(seqTimer);
      seqTimer = null;
    }
    document.querySelectorAll('.seq-cell.playing').forEach(el => el.classList.remove('playing'));
    const btn = document.getElementById('playSeqBtn');
    if (btn) btn.textContent = '▶ 16스텝 리듬 듣기';
  }

  function synthKick(ctx, time, distorted = false) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = distorted ? 'sawtooth' : 'sine';
    osc.frequency.setValueAtTime(155, time);
    osc.frequency.exponentialRampToValueAtTime(42, time + 0.09);
    gain.gain.setValueAtTime(distorted ? 0.32 : 0.48, time);
    gain.gain.exponentialRampToValueAtTime(0.001, time + 0.16);
    osc.connect(gain).connect(ctx.destination);
    osc.start(time);
    osc.stop(time + 0.17);
  }

  function synthSnare(ctx, time) {
    const bufSize = Math.floor(ctx.sampleRate * 0.11);
    const buf = ctx.createBuffer(1, bufSize, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < bufSize; i++) data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufSize * 0.32));
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const filter = ctx.createBiquadFilter();
    filter.type = 'highpass';
    filter.frequency.value = 950;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.28, time);
    gain.gain.exponentialRampToValueAtTime(0.01, time + 0.11);
    src.connect(filter).connect(gain).connect(ctx.destination);
    src.start(time);
  }

  function synthHat(ctx, time) {
    const bufSize = Math.floor(ctx.sampleRate * 0.04);
    const buf = ctx.createBuffer(1, bufSize, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < bufSize; i++) data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufSize * 0.22));
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const filter = ctx.createBiquadFilter();
    filter.type = 'highpass';
    filter.frequency.value = 5500;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.14, time);
    src.connect(filter).connect(gain).connect(ctx.destination);
    src.start(time);
  }

  function synthBass(ctx, time, durSec) {
    const osc = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const gain = ctx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(65.41, time); // C2
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(620, time);
    filter.frequency.exponentialRampToValueAtTime(180, time + durSec);
    gain.gain.setValueAtTime(0.18, time);
    gain.gain.exponentialRampToValueAtTime(0.005, time + durSec);
    osc.connect(filter).connect(gain).connect(ctx.destination);
    osc.start(time);
    osc.stop(time + durSec + 0.01);
  }

  function toggleSequencer(drumGrid, bpm, rhythmType) {
    if (seqTimer) {
      stopSequencer();
      return;
    }
    const ctx = ensureAudio();
    const playBpm = Math.min(260, Math.max(85, bpm || 160));
    const stepMs = (60 / playBpm / 4) * 1000;
    const stepSec = stepMs / 1000;
    seqStep = 0;
    const btn = document.getElementById('playSeqBtn');
    if (btn) btn.textContent = '■ 정지';

    const tick = () => {
      document.querySelectorAll('.seq-cell.playing').forEach(el => el.classList.remove('playing'));
      document.querySelectorAll(`.seq-cell[data-step="${seqStep}"]`).forEach(el => el.classList.add('playing'));
      const now = ctx.currentTime;
      if (drumGrid.kick?.[seqStep]) synthKick(ctx, now, rhythmType === 'distorted_kick');
      if (drumGrid.snare?.[seqStep]) synthSnare(ctx, now);
      if (drumGrid.hat?.[seqStep]) synthHat(ctx, now);
      if (drumGrid.bass?.[seqStep]) synthBass(ctx, now, stepSec * 0.85);
      seqStep = (seqStep + 1) % 16;
    };
    tick();
    seqTimer = setInterval(tick, stepMs);
  }

  const NOTE_SEMI = { C: 0, 'C#': 1, Db: 1, D: 2, 'D#': 3, Eb: 3, E: 4, F: 5, 'F#': 6, Gb: 6, G: 7, 'G#': 8, Ab: 8, A: 9, 'A#': 10, Bb: 10, B: 11 };
  function parseChordMidi(chordStr) {
    const m = chordStr.match(/^([A-G][#b]?)(.*)$/);
    if (!m) return [60, 64, 67];
    const root = 60 + (NOTE_SEMI[m[1]] ?? 0);
    const q = m[2];
    let iv = [0, 4, 7];
    if (q === 'm') iv = [0, 3, 7];
    else if (q === '7') iv = [0, 4, 7, 10];
    else if (q === 'maj7') iv = [0, 4, 7, 11];
    else if (q === 'm7') iv = [0, 3, 7, 10];
    return [root - 12, ...iv.map(s => root + s)];
  }

  function playChordProgression(chords) {
    stopSequencer();
    const ctx = ensureAudio();
    const now = ctx.currentTime + 0.03;
    const beatDur = 0.62;
    chords.forEach((ch, idx) => {
      const t0 = now + idx * beatDur;
      const notes = parseChordMidi(ch);
      notes.forEach(midi => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'triangle';
        osc.frequency.value = 440 * Math.pow(2, (midi - 69) / 12);
        gain.gain.setValueAtTime(0.001, t0);
        gain.gain.linearRampToValueAtTime(0.09, t0 + 0.04);
        gain.gain.exponentialRampToValueAtTime(0.002, t0 + beatDur - 0.02);
        osc.connect(gain).connect(ctx.destination);
        osc.start(t0);
        osc.stop(t0 + beatDur);
      });
    });
  }

  // ==================== YOUTUBE IFRAME PLAYER & LIVE CHORD SYNC ====================
  let ytPlayer = null;
  let ytReady = false;
  let pendingVideoId = null;
  let syncInterval = null;

  window.onYouTubeIframeAPIReady = () => {
    ytReady = true;
    if (pendingVideoId) loadYouTubeVideo(pendingVideoId);
  };

  function loadYouTubeVideo(videoId) {
    pendingVideoId = videoId;
    if (!ytReady || !window.YT || !window.YT.Player) return;
    if (ytPlayer && typeof ytPlayer.loadVideoById === 'function') {
      ytPlayer.loadVideoById(videoId);
      return;
    }
    ytPlayer = new window.YT.Player('ytPlayerMount', {
      videoId,
      playerVars: { rel: 0, modestbranding: 1, playsinline: 1 },
    });
  }

  function startChordSyncLoop() {
    if (syncInterval) clearInterval(syncInterval);
    syncInterval = setInterval(() => {
      if (!state.selectedTrack || !ytPlayer || typeof ytPlayer.getCurrentTime !== 'function') return;
      const tl = state.selectedTrack.chords_timeline || [];
      if (!tl.length) return;
      const curT = ytPlayer.getCurrentTime() || 0;
      let activeIdx = -1;
      for (let i = 0; i < tl.length; i++) {
        if (curT >= tl[i].time && curT < tl[i].end) {
          activeIdx = i;
          break;
        }
      }
      const nowEl = document.getElementById('liveChordNow');
      const cells = document.querySelectorAll('.chord-cell');
      cells.forEach((c, idx) => {
        const isAct = idx === activeIdx;
        if (c.classList.toggle('active', isAct) && isAct) {
          c.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        }
      });
      if (nowEl) {
        nowEl.textContent = activeIdx >= 0 ? tl[activeIdx].chord : '—';
      }
    }, 80);
  }

  // ==================== FILTER MATCHING ====================
  function matchesGenreFilter(g) {
    const f = state.filters;
    if (f.cluster !== 'all' && g.cluster !== f.cluster) return false;
    if (f.rhythm !== 'all' && g.rhythm_type !== f.rhythm) return false;
    if (f.scene !== 'all') {
      const sceneAliases = f.scene === 'maimai' ? ['maimai', 'Chunithm']
        : f.scene === 'DJMAX' ? ['DJMAX', 'EZ2ON']
        : f.scene === 'Project Sekai' ? ['Project Sekai', 'Vocaloid']
        : [f.scene];
      if (!g.scenes.some(s => sceneAliases.includes(s))) return false;
    }
    if (f.bpm !== 'all') {
      const [lo, hi] = f.bpm.split('-').map(Number);
      if (g.bpm_typical < lo || g.bpm_typical > hi) return false;
    }
    if (f.prog !== 'all' && !genreHasProgTag(g, f.prog)) {
      const anyTrack = state.tracks.some(t => t.primary_genre_id === g.id && trackHasProgTag(t, g, f.prog));
      if (!anyTrack) return false;
    }
    if (f.vocal !== 'all') {
      const anyVocalMatch = state.tracks.some(t => t.primary_genre_id === g.id && trackMatchesVocalFilter(t, f.vocal));
      if (!anyVocalMatch) return false;
    }
    if (f.q) {
      const q = f.q.toLowerCase();
      const hay = [
        g.name, g.name_ko, g.name_ja, g.description,
        ...(g.progressions || []).map(p => p.name + ' ' + p.numerals),
      ].join(' ').toLowerCase();
      if (!hay.includes(q)) {
        // Also check if any track in this genre matches query
        const hasTrackMatch = state.tracks.some(
          t => t.primary_genre_id === g.id && (t.title + ' ' + t.artist).toLowerCase().includes(q)
        );
        if (!hasTrackMatch) return false;
      }
    }
    return true;
  }

  function matchesTrackFilter(t) {
    const f = state.filters;
    const pg = state.genreMap.get(t.primary_genre_id);
    if (f.cluster !== 'all' && pg && pg.cluster !== f.cluster) return false;
    if (f.rhythm !== 'all' && (t.rhythm_type || pg?.rhythm_type) !== f.rhythm) return false;
    if (f.scene !== 'all') {
      const sceneAliases = f.scene === 'maimai' ? ['maimai', 'Chunithm']
        : f.scene === 'DJMAX' ? ['DJMAX', 'EZ2ON']
        : f.scene === 'Project Sekai' ? ['Project Sekai', 'Vocaloid']
        : [f.scene];
      const tScenes = [...(t.scenes || []), ...(pg?.scenes || [])];
      if (!tScenes.some(s => sceneAliases.includes(s))) return false;
    }
    if (f.bpm !== 'all') {
      const [lo, hi] = f.bpm.split('-').map(Number);
      const b = t.bpm || pg?.bpm_typical || 0;
      if (b < lo || b > hi) return false;
    }
    if (f.prog !== 'all' && !trackHasProgTag(t, pg, f.prog)) return false;
    if (f.vocal !== 'all' && !trackMatchesVocalFilter(t, f.vocal)) return false;
    if (f.q) {
      const q = f.q.toLowerCase();
      const hay = `${t.title} ${t.artist} ${t.progression_summary || ''} ${pg?.name || ''} ${pg?.name_ko || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  }

  const PROG_KEYWORDS = {
    royal_road: ['왕도', 'royal road', 'iv - v - iii - vi'],
    marusa: ['마루사', 'just the two of us', 'ivmaj7 - iii7 - vi7'],
    komuro: ['코무로', 'komuro', 'vi - iv - v - i'],
    aeolian_boss: ['보스 단조', '단조 보스', 'aeolian', 'i - bvi - bvii'],
    gothic_harmonic: ['고딕 화성단조', 'harmonic minor', 'i - iv - v7'],
    phrygian_pedal: ['프리지안', 'phrygian', 'i - bii'],
    canon: ['카논', '캐논', 'canon', 'i - v - vi - iii'],
    jazz_251: ['투파이브원', 'ii7 - v7', 'dorian'],
  };

  function genreHasProgTag(g, progKey) {
    if (progKey === 'all') return true;
    const kws = PROG_KEYWORDS[progKey] || [];
    const blob = (g.progressions || []).map(p => `${p.name} ${p.numerals}`).join(' ').toLowerCase();
    return kws.some(kw => blob.includes(kw));
  }

  function formatVocalTag(af) {
    const vt = af?.vocal_type || '';
    if (vt === 'vocal_synth') return '🤖 합성보컬';
    if (vt === 'vocal_human') return '🎤 보컬곡';
    if (vt === 'instrumental') return '🎹 연주곡';
    return '';
  }

  function trackMatchesVocalFilter(t, vf) {
    if (vf === 'all') return true;
    const vt = t.audio_features?.vocal_type || '';
    if (vf === 'vocal_any') return vt === 'vocal_synth' || vt === 'vocal_human' || Boolean(t.audio_features?.is_vocal);
    if (vf === 'vocal_synth') return vt === 'vocal_synth';
    if (vf === 'vocal_human') return vt === 'vocal_human';
    if (vf === 'instrumental') return vt === 'instrumental';
    return true;
  }

  function trackHasProgTag(t, pg, progKey) {
    if (progKey === 'all') return true;
    const tags = t.audio_features?.progression_tags || [];
    if (tags.includes(progKey)) return true;
    const kws = PROG_KEYWORDS[progKey] || [];
    const sum = (t.progression_summary || '').toLowerCase();
    if (kws.some(kw => sum.includes(kw))) return true;
    return !t.analyzed_audio && pg ? genreHasProgTag(pg, progKey) : false;
  }
  const canvas = document.getElementById('atlasCanvas');
  const ctx2d = canvas.getContext('2d');
  const tooltipEl = document.getElementById('mapTooltip');

  function worldToScreen(wx, wy) {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const scale = Math.min(w, h) * 0.0043 * state.cam.zoom;
    return [
      w * 0.5 + (wx - state.cam.x) * scale,
      h * 0.5 - (wy - state.cam.y) * scale, // +y is UP (faster BPM)
    ];
  }

  function screenToWorld(sx, sy) {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const scale = Math.min(w, h) * 0.0043 * state.cam.zoom;
    return [
      (sx - w * 0.5) / scale + state.cam.x,
      -(sy - h * 0.5) / scale + state.cam.y,
    ];
  }

  function flyTo(wx, wy, zoom = 1.65) {
    state.cam.targetX = wx;
    state.cam.targetY = wy;
    state.cam.targetZoom = zoom;
    state.cam.animating = true;
  }

  function resizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.parentElement.clientWidth;
    const h = canvas.parentElement.clientHeight;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function drawAtlas() {
    if (state.cam.animating) {
      state.cam.x += (state.cam.targetX - state.cam.x) * 0.14;
      state.cam.y += (state.cam.targetY - state.cam.y) * 0.14;
      state.cam.zoom += (state.cam.targetZoom - state.cam.zoom) * 0.14;
      if (
        Math.abs(state.cam.targetX - state.cam.x) < 0.08 &&
        Math.abs(state.cam.targetY - state.cam.y) < 0.08 &&
        Math.abs(state.cam.targetZoom - state.cam.zoom) < 0.005
      ) {
        state.cam.x = state.cam.targetX;
        state.cam.y = state.cam.targetY;
        state.cam.zoom = state.cam.targetZoom;
        state.cam.animating = false;
      }
    }

    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    ctx2d.clearRect(0, 0, w, h);

    // 1. Subtle coordinate crosshair & grid
    const [cx0, cy0] = worldToScreen(0, 0);
    ctx2d.strokeStyle = 'rgba(148, 163, 196, 0.08)';
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    ctx2d.moveTo(0, cy0); ctx2d.lineTo(w, cy0);
    ctx2d.moveTo(cx0, 0); ctx2d.lineTo(cx0, h);
    ctx2d.stroke();

    // 2. Soft Cluster Nebulae
    const clusterCentroids = new Map();
    for (const g of state.genres) {
      if (!clusterCentroids.has(g.cluster)) {
        clusterCentroids.set(g.cluster, { sx: 0, sy: 0, n: 0, color: g.color });
      }
      const c = clusterCentroids.get(g.cluster);
      const [sx, sy] = worldToScreen(g.x, g.y);
      c.sx += sx; c.sy += sy; c.n += 1;
    }
    for (const c of clusterCentroids.values()) {
      const mx = c.sx / c.n;
      const my = c.sy / c.n;
      const rad = 135 * Math.sqrt(state.cam.zoom);
      const grad = ctx2d.createRadialGradient(mx, my, 8, mx, my, rad);
      grad.addColorStop(0, c.color + '1c');
      grad.addColorStop(1, c.color + '00');
      ctx2d.fillStyle = grad;
      ctx2d.beginPath();
      ctx2d.arc(mx, my, rad, 0, Math.PI * 2);
      ctx2d.fill();
    }

    const activeGenre = state.selectedGenreId || (state.hoveredItem?.kind === 'genre' ? state.hoveredItem.id : null);

    // 3. Neighbor Similarity Edges
    if (state.showEdges) {
      for (const g of state.genres) {
        const gMatch = matchesGenreFilter(g);
        const [x1, y1] = worldToScreen(g.x, g.y);
        for (const nid of (g.neighbors || [])) {
          if (nid < g.id) continue;
          const ng = state.genreMap.get(nid);
          if (!ng) continue;
          const [x2, y2] = worldToScreen(ng.x, ng.y);
          const isHighlighted = activeGenre && (activeGenre === g.id || activeGenre === nid);
          ctx2d.strokeStyle = isHighlighted
            ? g.color + 'aa'
            : (gMatch && matchesGenreFilter(ng) ? 'rgba(148, 163, 196, 0.13)' : 'rgba(148, 163, 196, 0.03)');
          ctx2d.lineWidth = isHighlighted ? 1.8 : 1;
          ctx2d.beginPath();
          ctx2d.moveTo(x1, y1);
          ctx2d.lineTo(x2, y2);
          ctx2d.stroke();
        }
      }
    }

    // 4. Track Satellite Pins
    if (state.showTracks) {
      for (const t of state.tracks) {
        const vis = matchesTrackFilter(t);
        const [sx, sy] = worldToScreen(t.x, t.y);
        if (sx < -20 || sx > w + 20 || sy < -20 || sy > h + 20) continue;
        const pg = state.genreMap.get(t.primary_genre_id);
        const col = pg ? pg.color : '#ffffff';
        const isSel = state.selectedTrack && state.selectedTrack.id === t.id;
        const isHov = state.hoveredItem?.kind === 'track' && state.hoveredItem.id === t.id;

        ctx2d.save();
        ctx2d.globalAlpha = vis ? (isSel || isHov ? 1.0 : 0.78) : 0.10;
        const r = isSel || isHov ? 6.2 : (t.analyzed_audio ? 4.4 : 3.3);

        ctx2d.translate(sx, sy);
        ctx2d.rotate(Math.PI / 4);
        ctx2d.fillStyle = isSel ? '#ffffff' : col;
        ctx2d.fillRect(-r * 0.75, -r * 0.75, r * 1.5, r * 1.5);
        if (t.analyzed_audio || isSel) {
          ctx2d.strokeStyle = '#ffffff';
          ctx2d.lineWidth = isSel ? 2 : 1;
          ctx2d.strokeRect(-r * 0.95, -r * 0.95, r * 1.9, r * 1.9);
        }
        ctx2d.restore();
      }
    }

    // 5. Genre Nodes & De-cluttered Labels
    const placedLabelBoxes = [];
    const sortedGenres = [...state.genres].sort((a, b) => {
      const pa = (state.selectedGenreId === a.id ? 100 : 0) + (state.hoveredItem?.id === a.id ? 90 : 0) + (a.track_count || 0);
      const pb = (state.selectedGenreId === b.id ? 100 : 0) + (state.hoveredItem?.id === b.id ? 90 : 0) + (b.track_count || 0);
      return pb - pa;
    });

    for (const g of sortedGenres) {
      const vis = matchesGenreFilter(g);
      const [sx, sy] = worldToScreen(g.x, g.y);
      if (sx < -60 || sx > w + 60 || sy < -40 || sy > h + 40) continue;

      const isSel = state.selectedGenreId === g.id;
      const isHov = state.hoveredItem?.kind === 'genre' && state.hoveredItem.id === g.id;
      const isNeighbor = activeGenre && state.genreMap.get(activeGenre)?.neighbors?.includes(g.id);

      const baseR = 6.8 + Math.min(5.5, Math.sqrt(g.track_count || 0) * 1.4);
      const r = (isSel || isHov ? baseR * 1.32 : baseR) * Math.min(1.35, Math.max(0.82, Math.sqrt(state.cam.zoom)));

      ctx2d.save();
      ctx2d.globalAlpha = vis ? 1.0 : 0.14;

      if (isSel || isHov) {
        ctx2d.shadowColor = g.color;
        ctx2d.shadowBlur = 18;
      }

      ctx2d.fillStyle = g.color;
      ctx2d.beginPath();
      ctx2d.arc(sx, sy, r, 0, Math.PI * 2);
      ctx2d.fill();

      ctx2d.shadowBlur = 0;
      ctx2d.strokeStyle = isSel ? '#ffffff' : (isNeighbor ? '#eef2ff' : 'rgba(9, 11, 16, 0.85)');
      ctx2d.lineWidth = isSel ? 2.5 : (isNeighbor ? 1.6 : 1.2);
      ctx2d.stroke();

      // Label visibility scales cleanly with zoom + collision culling
      if (vis && (state.cam.zoom >= 0.82 || isSel || isHov || (g.track_count || 0) >= 2)) {
        const fontSize = isSel || isHov ? 12.5 : (state.cam.zoom >= 1.4 ? 11.2 : 10.2);
        ctx2d.font = `${isSel || isHov ? '800' : '700'} ${fontSize}px Pretendard, sans-serif`;
        ctx2d.textAlign = 'center';
        const shortName = g.name.includes(' / ') ? g.name.split(' / ')[0] : g.name;
        const label = state.cam.zoom >= 1.55 || isSel || isHov ? `${shortName} · ${g.name_ko}` : shortName;
        const tw = ctx2d.measureText(label).width + 10;
        const th = fontSize + 4;
        const lx = sx - tw / 2;
        const ly = sy + r + 3;

        let collides = false;
        if (!isSel && !isHov) {
          for (const b of placedLabelBoxes) {
            if (lx < b.x + b.w && lx + tw > b.x && ly < b.y + b.h && ly + th > b.y) {
              collides = true;
              break;
            }
          }
        }
        if (!collides) {
          placedLabelBoxes.push({ x: lx, y: ly, w: tw, h: th });
          ctx2d.fillStyle = 'rgba(9, 11, 16, 0.86)';
          ctx2d.fillText(label, sx + 1, sy + r + 13);
          ctx2d.fillStyle = isSel ? '#ffffff' : '#dce4ff';
          ctx2d.fillText(label, sx, sy + r + 12);
        }
      }
      ctx2d.restore();
    }

    requestAnimationFrame(drawAtlas);
  }

  // ==================== HIT TESTING & CAMERA CONTROLS ====================
  function hitTest(mx, my) {
    for (let i = state.genres.length - 1; i >= 0; i--) {
      const g = state.genres[i];
      if (!matchesGenreFilter(g)) continue;
      const [sx, sy] = worldToScreen(g.x, g.y);
      const dx = mx - sx, dy = my - sy;
      if (dx * dx + dy * dy <= 14 * 14) return { kind: 'genre', id: g.id, data: g, sx, sy };
    }
    if (state.showTracks) {
      for (let i = state.tracks.length - 1; i >= 0; i--) {
        const t = state.tracks[i];
        if (!matchesTrackFilter(t)) continue;
        const [sx, sy] = worldToScreen(t.x, t.y);
        const dx = mx - sx, dy = my - sy;
        if (dx * dx + dy * dy <= 9 * 9) return { kind: 'track', id: t.id, data: t, sx, sy };
      }
    }
    return null;
  }

  let drag = null;
  canvas.addEventListener('pointerdown', e => {
    drag = { startX: e.clientX, startY: e.clientY, camX: state.cam.x, camY: state.cam.y, moved: false };
    state.cam.animating = false;
  });

  window.addEventListener('pointermove', e => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (drag) {
      const dx = e.clientX - drag.startX;
      const dy = e.clientY - drag.startY;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) drag.moved = true;
      const scale = Math.min(canvas.clientWidth, canvas.clientHeight) * 0.0043 * state.cam.zoom;
      state.cam.x = drag.camX - dx / scale;
      state.cam.y = drag.camY + dy / scale;
      tooltipEl.hidden = true;
      return;
    }

    if (mx < 0 || my < 0 || mx > rect.width || my > rect.height) {
      state.hoveredItem = null;
      tooltipEl.hidden = true;
      return;
    }

    const hit = hitTest(mx, my);
    state.hoveredItem = hit;
    canvas.style.cursor = hit ? 'pointer' : 'grab';
    if (hit) {
      tooltipEl.hidden = false;
      tooltipEl.style.left = `${Math.min(rect.width - 240, mx + 14)}px`;
      tooltipEl.style.top = `${Math.max(10, my - 10)}px`;
      if (hit.kind === 'genre') {
        const g = hit.data;
        tooltipEl.innerHTML = `<strong style="color:${g.color}">${g.name} (${g.name_ko})</strong><br/><span style="color:#9aa5c4">${g.bpm_min}~${g.bpm_max} BPM · ${g.time_sig} · ${g.track_count || 0}곡</span>`;
      } else {
        const t = hit.data;
        const pg = state.genreMap.get(t.primary_genre_id);
        tooltipEl.innerHTML = `<strong>♪ ${escapeHtml(t.title)}</strong><br/><span style="color:#9aa5c4">${escapeHtml(t.artist)} · ${pg ? pg.name : ''} · ${t.bpm ? t.bpm + ' BPM' : ''}</span>`;
      }
    } else {
      tooltipEl.hidden = true;
    }
  });

  window.addEventListener('pointerup', e => {
    if (!drag) return;
    const wasClick = !drag.moved;
    drag = null;
    if (!wasClick) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (mx < 0 || my < 0 || mx > rect.width || my > rect.height) return;
    const hit = hitTest(mx, my);
    if (hit?.kind === 'genre') selectGenre(hit.id, true);
    else if (hit?.kind === 'track') selectTrack(hit.id, true);
  });

  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    state.cam.animating = false;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const [wxBefore, wyBefore] = screenToWorld(mx, my);
    const factor = e.deltaY < 0 ? 1.16 : 0.86;
    state.cam.zoom = Math.max(0.55, Math.min(4.5, state.cam.zoom * factor));
    const [wxAfter, wyAfter] = screenToWorld(mx, my);
    state.cam.x += wxBefore - wxAfter;
    state.cam.y += wyBefore - wyAfter;
  }, { passive: false });

  // ==================== INSPECTOR VIEWS ====================
  function escapeHtml(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function buildStepSequencerHTML(drumGrid) {
    const rows = [
      ['KICK', 'kick'],
      ['SNARE', 'snare'],
      ['HAT', 'hat'],
      ['BASS', 'bass'],
    ];
    return `<div class="step-sequencer">` + rows.map(([label, key]) => {
      const steps = drumGrid?.[key] || new Array(16).fill(0);
      const cells = steps.slice(0, 16).map((on, idx) => {
        const cls = `seq-cell ${key}${on ? ' on' : ''}${idx % 4 === 0 ? ' beat-start' : ''}`;
        return `<span class="${cls}" data-step="${idx}"></span>`;
      }).join('');
      return `<div class="seq-row"><span class="seq-label">${label}</span>${cells}</div>`;
    }).join('') + `</div>`;
  }

  function selectGenre(genreId, moveCam = false) {
    stopSequencer();
    const g = state.genreMap.get(genreId);
    if (!g) return;
    state.selectedGenreId = genreId;
    state.selectedTrack = null;
    if (moveCam) flyTo(g.x, g.y, Math.max(state.cam.zoom, 1.55));

    document.getElementById('inspectorEmpty').hidden = true;
    document.getElementById('trackDetailView').hidden = true;
    const view = document.getElementById('genreDetailView');
    view.hidden = false;

    const genreTracks = state.tracks.filter(t =>
      t.primary_genre_id === g.id || (t.genre_blend || []).some(b => b.genre_id === g.id && b.score >= 0.22)
    );

    const progsHtml = (g.progressions || []).map((p, idx) => `
      <div class="prog-item">
        <div>
          <div class="prog-title">${escapeHtml(p.name)} · <span style="color:#9aa5c4">${escapeHtml(p.numerals)}</span></div>
          <div class="prog-chords">${(p.chords || []).join(' → ')}</div>
        </div>
        <button class="btn btn-ghost btn-sm play-prog-btn" data-prog-idx="${idx}">♪ 화음</button>
      </div>
    `).join('');

    const neighborsHtml = (g.neighbors || []).map(nid => {
      const ng = state.genreMap.get(nid);
      return ng ? `<button class="chip neighbor-jump-btn" data-gid="${ng.id}" style="border-left:3px solid ${ng.color}">${escapeHtml(ng.name)}</button>` : '';
    }).join('');

    const tracksHtml = genreTracks.length
      ? `<div class="track-list">` + genreTracks.slice(0, 18).map(t => {
          const vLabel = formatVocalTag(t.audio_features);
          return `
          <div class="track-row" data-tid="${t.id}">
            <img class="track-thumb" src="${escapeHtml(t.thumbnail_url)}" alt="" loading="lazy" />
            <div class="track-meta">
              <div class="t-title">${escapeHtml(t.title)}</div>
              <div class="t-artist">${escapeHtml(t.artist)} · ${t.bpm ? t.bpm + ' BPM' : ''}${vLabel ? ` · ${vLabel}` : ''}${t.analyzed_audio ? ' · ⚡신경망' : ''}</div>
            </div>
          </div>
          `;
        }).join('') + `</div>`
      : `<p style="font-size:12px;color:var(--text-muted)">아직 등록된 곡이 없습니다. 우측 상단 <strong>+ YouTube 분석</strong>으로 곡이나 재생목록을 추가해 보세요!</p>`;

    view.innerHTML = `
      <div class="genre-title-block">
        <div class="cluster-tag" style="color:${g.color}">● ${escapeHtml(g.cluster_label)}</div>
        <h2>${escapeHtml(g.name)}</h2>
        <div class="genre-sub-names">${escapeHtml(g.name_ko)} · ${escapeHtml(g.name_ja)}</div>
      </div>

      <div class="metric-grid">
        <div class="metric-card">
          <div class="m-label">BPM RANGE</div>
          <div class="m-val">${g.bpm_min}~${g.bpm_max}</div>
        </div>
        <div class="metric-card">
          <div class="m-label">TYPICAL</div>
          <div class="m-val">${g.bpm_typical} BPM</div>
        </div>
        <div class="metric-card">
          <div class="m-label">METER</div>
          <div class="m-val">${escapeHtml(g.time_sig)}</div>
        </div>
      </div>

      <div class="desc-box">
        <div>${escapeHtml(g.description)}</div>
        ${g.diff_note ? `<div class="diff-callout">💡 구분 포인트: ${escapeHtml(g.diff_note)}</div>` : ''}
      </div>

      <div class="section-card">
        <div class="section-head">
          <h3>대표 16스텝 리듬 · 베이스 패턴</h3>
          <button class="btn btn-primary btn-sm" id="playSeqBtn">▶ 16스텝 리듬 듣기</button>
        </div>
        ${buildStepSequencerHTML(g.drum_grid)}
      </div>

      <div class="section-card">
        <div class="section-head">
          <h3>주요 스케일 & 대표 코드 진행</h3>
        </div>
        <div class="chip-list" style="margin-bottom:10px">
          ${(g.scales || []).map(s => `<span class="chip static">${escapeHtml(s)}</span>`).join('')}
        </div>
        ${progsHtml}
      </div>

      <div class="section-card">
        <div class="section-head"><h3>사운드 시그니처 & 주요 수록 무대</h3></div>
        <div class="chip-list" style="margin-bottom:8px">
          ${(g.traits || []).map(tr => `<span class="chip static">${escapeHtml(tr)}</span>`).join('')}
        </div>
        <div class="chip-list">
          ${(g.scenes || []).map(sc => `<span class="chip static" style="color:var(--cyan)">#${escapeHtml(sc)}</span>`).join('')}
        </div>
      </div>

      <div class="section-card">
        <div class="section-head"><h3>인접·파생 장르 이동</h3></div>
        <div class="chip-list">${neighborsHtml}</div>
      </div>

      <div class="section-card">
        <div class="section-head"><h3>수록·연관 트랙 (${genreTracks.length})</h3></div>
        ${tracksHtml}
      </div>
    `;

    document.getElementById('playSeqBtn').onclick = () => toggleSequencer(g.drum_grid, g.bpm_typical, g.rhythm_type);
    view.querySelectorAll('.play-prog-btn').forEach(btn => {
      btn.onclick = () => {
        const p = g.progressions[Number(btn.dataset.progIdx)];
        if (p?.chords) playChordProgression(p.chords);
      };
    });
    view.querySelectorAll('.neighbor-jump-btn').forEach(btn => {
      btn.onclick = () => selectGenre(btn.dataset.gid, true);
    });
    view.querySelectorAll('.track-row').forEach(row => {
      row.onclick = () => selectTrack(Number(row.dataset.tid), true);
    });
  }

  async function selectTrack(trackId, moveCam = false) {
    stopSequencer();
    const res = await fetch(`/api/tracks/${trackId}`);
    if (!res.ok) return;
    const t = await res.json();
    state.selectedTrack = t;
    state.selectedGenreId = t.primary_genre_id;
    if (moveCam) flyTo(t.x, t.y, Math.max(state.cam.zoom, 1.8));

    document.getElementById('inspectorEmpty').hidden = true;
    document.getElementById('genreDetailView').hidden = true;
    const view = document.getElementById('trackDetailView');
    view.hidden = false;

    const af = t.audio_features || {};
    const confPct = af.genre_confidence ? Math.round(af.genre_confidence * 100) : null;
    const isLowConf = Boolean(af.low_confidence);
    const modelBadge = t.analyzed_audio
      ? (isLowConf
          ? `⚠ AI 복합장르 (${confPct || 40}%)`
          : `⚡ EffNet 신경망 분석${confPct ? ` (${confPct}%)` : ''}`)
      : '태그 기반 매핑';

    const pg = state.genreMap.get(t.primary_genre_id);
    const vocalBadge = formatVocalTag(af);
    document.getElementById('trackHeaderMount').innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:6px;flex-wrap:wrap">
        <button class="btn btn-ghost btn-sm" id="backToGenreBtn">← ${escapeHtml(pg ? pg.name : '장르 보기')}</button>
        <div style="display:flex;gap:5px;align-items:center">
          ${vocalBadge ? `<span class="stats-badge" style="color:var(--cyan);border-color:rgba(34,211,238,0.35)">${escapeHtml(vocalBadge)}</span>` : ''}
          <span class="stats-badge" style="${isLowConf && t.analyzed_audio ? 'border-color:#f59e0b;color:#fbbf24' : ''}">${escapeHtml(modelBadge)}</span>
        </div>
      </div>
      <h2 style="font-size:18px;font-weight:800;line-height:1.35">${escapeHtml(t.title)}</h2>
      <div class="genre-sub-names">${escapeHtml(t.artist)} ${t.circle_or_label ? `· ${escapeHtml(t.circle_or_label)}` : ''}</div>
    `;
    document.getElementById('backToGenreBtn').onclick = () => {
      if (pg) selectGenre(pg.id, false);
    };

    loadYouTubeVideo(t.youtube_id);

    const tl = t.chords_timeline || [];
    const syncMount = document.getElementById('trackChordSyncMount');
    if (t.analyzed_audio && tl.length > 0) {
      const editedCount = af.user_edited_chords || 0;
      syncMount.innerHTML = `
        <div class="section-card">
          <div class="chord-live-banner">
            <div style="min-width:0;flex:1">
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                <span style="font-size:10px;font-weight:700;color:var(--text-sub)">LIVE VITERBI CHORD SYNC</span>
                <button class="btn btn-ghost btn-sm" id="toggleChordEditBtn" style="height:22px;padding:0 8px;font-size:10.5px">
                  ${state.chordEditMode ? '✓ 편집 종료' : '✎ 코드 교정'}
                </button>
                ${editedCount > 0 ? `<span style="font-size:10px;color:var(--cyan)">교정됨 (${editedCount})</span>` : ''}
              </div>
              <div style="font-size:11.5px;color:var(--text-main);margin-top:3px">${escapeHtml(t.progression_summary || (state.chordEditMode ? '수정할 마디 셀을 클릭해 코드를 입력하세요 (예: Fmaj7, G/B)' : '마디 클릭 시 재생 이동 · ✎ 코드 교정 지원'))}</div>
            </div>
            <div class="chord-now" id="liveChordNow">—</div>
          </div>
          <div class="chord-grid-scroll">
            ${tl.map((item, idx) => `
              <div class="chord-cell ${item.edited ? 'user-edited' : ''} ${item.conf && item.conf < 0.42 ? 'low-conf-chord' : ''}" data-seek="${item.time}" data-cidx="${idx}" title="${item.roman ? `${item.roman} · ` : ''}신뢰도 ${Math.round((item.conf || 0.7) * 100)}%">
                <span>${escapeHtml(item.chord)}</span>
                <small>${item.roman ? `${escapeHtml(item.roman)} · ` : ''}B${item.bar}${escapeHtml(item.sub || '')}</small>
              </div>
            `).join('')}
          </div>
        </div>
      `;
      document.getElementById('toggleChordEditBtn').onclick = () => {
        state.chordEditMode = !state.chordEditMode;
        selectTrack(t.id, false);
      };
      syncMount.querySelectorAll('.chord-cell').forEach(cell => {
        cell.onclick = async () => {
          const cidx = Number(cell.dataset.cidx);
          if (state.chordEditMode) {
            const curItem = tl[cidx];
            const nextChord = window.prompt(`Bar ${curItem.bar}${curItem.sub || ''} 코드 교정 (분수 코드 예: G/B, F#m7b5):`, curItem.chord);
            if (nextChord && nextChord.trim() && nextChord.trim() !== curItem.chord) {
              const r = await fetch(`/api/tracks/${t.id}/chords`, {
                method: 'PATCH',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ edits: [{ index: cidx, chord: nextChord.trim() }] }),
              });
              if (r.ok) {
                await loadBootstrap();
                await selectTrack(t.id, false);
              }
            }
            return;
          }
          const sec = Number(cell.dataset.seek);
          if (ytPlayer && typeof ytPlayer.seekTo === 'function') {
            ytPlayer.seekTo(sec, true);
            ytPlayer.playVideo?.();
          }
        };
      });
      startChordSyncLoop();
    } else {
      syncMount.innerHTML = `
        <div class="section-card" style="display:flex;align-items:center;justify-content:space-between;gap:10px">
          <div style="font-size:12px;color:var(--text-sub);line-height:1.45">
            오픈 DB 태그로 수집된 곡입니다.<br/>실제 음원에서 <strong>Viterbi 반마디 코드·EffNet 신경망 장르·드럼 지문</strong>을 추출할 수 있습니다.
          </div>
          <button class="btn btn-primary btn-sm" id="upgradeTrackDspBtn">⚡ 오디오 정밀 분석</button>
        </div>
      `;
      document.getElementById('upgradeTrackDspBtn').onclick = () => triggerAnalyzeJob({ track_id: t.id });
    }

    const blendHtml = (t.genre_blend || []).map(b => {
      const indepPct = b.affinity_pct != null ? b.affinity_pct : Math.round((b.score || 0) * 100);
      const warnTag = b.low_precision ? '<span title="실험적 추정 (신뢰도 낮음)" style="color:#fbbf24;margin-left:4px">⚠</span>' : '';
      return `
        <div class="blend-bar-row" data-gid="${b.genre_id}">
          <div class="blend-bar-top">
            <span>${escapeHtml(b.name)} <small style="color:var(--text-sub)">${escapeHtml(b.name_ko || '')}</small>${warnTag}</span>
            <span style="color:${b.color}">${indepPct}%</span>
          </div>
          <div class="blend-bar-bg">
            <div class="blend-bar-fill" style="width:${Math.min(100, indepPct)}%;background:${b.color}"></div>
          </div>
        </div>
      `;
    }).join('');

    const discogsStyles = (af.top_discogs_styles || []).slice(0, 5);
    const discogsHtml = discogsStyles.length
      ? `<div style="margin-top:10px;padding-top:8px;border-top:1px solid var(--border);font-size:11px;color:var(--text-muted)">
           <div style="margin-bottom:5px;font-weight:700;letter-spacing:0.3px">EFFNET NEURAL TIMBRE SIGNALS</div>
           <div class="chip-list">
             ${discogsStyles.map(ds => `<span class="chip static" style="font-size:10.5px">${escapeHtml(ds.style.split('---').pop())} ${Math.round(ds.prob * 100)}%</span>`).join('')}
           </div>
         </div>`
      : '';

    document.getElementById('trackAnalysisMount').innerHTML = `
      <div class="metric-grid" style="margin-bottom:12px">
        <div class="metric-card">
          <div class="m-label">DETECTED BPM</div>
          <div class="m-val">${t.bpm || '—'} ${t.is_soflan ? '<span style="color:var(--coral);font-size:10px">SOFLAN</span>' : ''}</div>
        </div>
        <div class="metric-card">
          <div class="m-label">KEY / SCALE</div>
          <div class="m-val" style="font-size:12px">${escapeHtml(t.musical_key || '—')}</div>
        </div>
        <div class="metric-card">
          <div class="m-label">RHYTHM</div>
          <div class="m-val" style="font-size:11.5px">${escapeHtml((t.rhythm_type || '').replace('_', ' '))}</div>
        </div>
      </div>

      <div class="section-card" style="margin-bottom:12px">
        <div class="section-head">
          <h3>AI 장르 적합도 (독립 추정 %)</h3>
          <span style="font-size:10.5px;color:var(--text-muted)">${af.user_verified_genre_id ? '✓ 정답 학습됨' : '합산 100% 비강제'}</span>
        </div>
        ${blendHtml}
        ${discogsHtml}
        <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border);display:flex;gap:6px;align-items:center;flex-wrap:wrap">
          <select id="retrainGenreSelect" class="filter-select" style="flex:1;min-width:140px;height:30px;font-size:11.5px">
            ${state.genres.map(g => `<option value="${g.id}" ${g.id === t.primary_genre_id ? 'selected' : ''}>${escapeHtml(g.name)} (${escapeHtml(g.name_ko)})</option>`).join('')}
          </select>
          <select id="retrainVocalSelect" class="filter-select" style="width:108px;height:30px;font-size:11.5px">
            <option value="vocal_synth" ${af.vocal_type === 'vocal_synth' ? 'selected' : ''}>🤖 합성보컬</option>
            <option value="vocal_human" ${af.vocal_type === 'vocal_human' ? 'selected' : ''}>🎤 사람보컬</option>
            <option value="instrumental" ${af.vocal_type === 'instrumental' ? 'selected' : ''}>🎹 연주곡</option>
          </select>
          <button class="btn btn-primary btn-sm" id="applyGenreRetrainBtn" style="height:30px">✓ 정답 지정·재학습</button>
        </div>
      </div>

      <div class="section-card">
        <div class="section-head">
          <h3>추출된 16스텝 리듬 지문</h3>
          <button class="btn btn-ghost btn-sm" id="playSeqBtn">▶ 패턴 재생</button>
        </div>
        ${buildStepSequencerHTML(t.drum_grid)}
      </div>
    `;

    document.querySelectorAll('.blend-bar-row').forEach(el => {
      el.onclick = () => selectGenre(el.dataset.gid, true);
    });
    const retrainBtn = document.getElementById('applyGenreRetrainBtn');
    if (retrainBtn) {
      retrainBtn.onclick = async () => {
        const gid = document.getElementById('retrainGenreSelect').value;
        const vtype = document.getElementById('retrainVocalSelect').value;
        retrainBtn.disabled = true;
        retrainBtn.textContent = '재학습 중...';
        const r = await fetch(`/api/tracks/${t.id}/genre`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ genre_id: gid, vocal_type: vtype }),
        });
        if (r.ok) {
          await loadBootstrap();
          await selectTrack(t.id, true);
        } else {
          retrainBtn.disabled = false;
          retrainBtn.textContent = '✓ 정답 지정·재학습';
        }
      };
    }
    const seqBtn = document.getElementById('playSeqBtn');
    if (seqBtn) seqBtn.onclick = () => toggleSequencer(t.drum_grid, t.bpm || 160, t.rhythm_type);
  }

  // ==================== ANALYZE & OPEN-DB SYNC JOBS ====================
  const modal = document.getElementById('analyzeModal');
  const jobBox = document.getElementById('jobStatusBox');
  const jobFill = document.getElementById('jobBarFill');
  const jobText = document.getElementById('jobStatusText');

  async function triggerAnalyzeJob(payload) {
    modal.hidden = false;
    jobBox.hidden = false;
    jobFill.style.width = '8%';
    jobText.textContent = '분석 작업을 시작합니다...';
    document.getElementById('startAnalyzeBtn').disabled = true;

    try {
      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error('분석 요청 실패');
      const { job_id } = await res.json();
      pollJob(job_id);
    } catch (err) {
      jobText.textContent = `오류: ${err.message}`;
      document.getElementById('startAnalyzeBtn').disabled = false;
    }
  }

  async function pollJob(jobId) {
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`/api/jobs/${jobId}`);
        if (!res.ok) return;
        const job = await res.json();
        jobFill.style.width = `${job.progress || 10}%`;
        jobText.textContent = job.message || '';

        if (job.status === 'done') {
          clearInterval(timer);
          document.getElementById('startAnalyzeBtn').disabled = false;
          await loadBootstrap();
          setTimeout(() => {
            modal.hidden = true;
            jobBox.hidden = true;
            if (job.track?.id) {
              selectTrack(job.track.id, true);
            }
          }, 450);
        } else if (job.status === 'error') {
          clearInterval(timer);
          document.getElementById('startAnalyzeBtn').disabled = false;
          jobText.textContent = `실패: ${job.message}`;
        }
      } catch (_) {}
    }, 650);
  }

  // ==================== BOOTSTRAP & UI BINDINGS ====================
  async function loadBootstrap() {
    const res = await fetch('/api/bootstrap');
    const data = await res.json();
    state.genres = data.genres || [];
    state.genreMap = new Map(state.genres.map(g => [g.id, g]));
    state.tracks = data.tracks || [];
    state.clusters = data.clusters || [];

    document.getElementById('headerStatsBadge').textContent =
      `${data.stats.genre_count} GENRES · ${data.stats.track_count} TRACKS`;

    // Populate cluster dropdown & legend once
    const cf = document.getElementById('clusterFilter');
    if (cf.options.length <= 1) {
      for (const c of state.clusters) {
        const opt = document.createElement('option');
        opt.value = c.id;
        opt.textContent = `${c.label} (${c.count})`;
        cf.appendChild(opt);
      }
    }

    const meg = document.getElementById('modalExpectedGenre');
    if (meg && meg.options.length <= 1) {
      for (const g of state.genres) {
        const opt = document.createElement('option');
        opt.value = g.id;
        opt.textContent = `🎯 학습 정답 지정: ${g.name} (${g.name_ko})`;
        meg.appendChild(opt);
      }
    }

    const leg = document.getElementById('clusterLegend');
    leg.innerHTML = state.clusters.map(c => `
      <button class="legend-pill ${state.filters.cluster === c.id ? 'active' : ''}" data-cid="${c.id}">
        <span class="legend-dot" style="background:${c.color}"></span>
        <span>${escapeHtml(c.label)}</span>
      </button>
    `).join('');
    leg.querySelectorAll('.legend-pill').forEach(btn => {
      btn.onclick = () => {
        const cid = btn.dataset.cid;
        state.filters.cluster = state.filters.cluster === cid ? 'all' : cid;
        cf.value = state.filters.cluster;
        loadBootstrapUIOnly();
      };
    });

    const picks = document.getElementById('quickGenrePicks');
    if (picks && !picks.children.length) {
      const featured = ['artcore', 'j-pop-rock', 'j-core', 'hi-tech-psytrance', 'kawaii-future-bass', 'renaissance-hardcore', 'speedcore', 'vocaloid-rock'];
      picks.innerHTML = featured.map(id => {
        const g = state.genreMap.get(id);
        return g ? `<button class="chip" data-gid="${g.id}" style="border-left:3px solid ${g.color}">${escapeHtml(g.name)}</button>` : '';
      }).join('');
      picks.querySelectorAll('.chip').forEach(b => {
        b.onclick = () => selectGenre(b.dataset.gid, true);
      });
    }
  }

  function loadBootstrapUIOnly() {
    document.querySelectorAll('.legend-pill').forEach(btn => {
      btn.classList.toggle('active', state.filters.cluster === btn.dataset.cid);
    });
  }

  document.getElementById('searchInput').addEventListener('input', e => { state.filters.q = e.target.value.trim(); });
  document.getElementById('clusterFilter').addEventListener('change', e => {
    state.filters.cluster = e.target.value;
    loadBootstrapUIOnly();
  });
  document.getElementById('rhythmFilter').addEventListener('change', e => { state.filters.rhythm = e.target.value; });
  document.getElementById('sceneFilter').addEventListener('change', e => { state.filters.scene = e.target.value; });
  document.getElementById('bpmFilter').addEventListener('change', e => { state.filters.bpm = e.target.value; });
  document.getElementById('vocalFilter').addEventListener('change', e => { state.filters.vocal = e.target.value; });
  document.getElementById('progFilter').addEventListener('change', e => { state.filters.prog = e.target.value; });

  document.getElementById('toggleTracksOnMap').addEventListener('change', e => { state.showTracks = e.target.checked; });
  document.getElementById('toggleEdgesOnMap').addEventListener('change', e => { state.showEdges = e.target.checked; });

  document.getElementById('zoomInBtn').onclick = () => { state.cam.zoom = Math.min(4.5, state.cam.zoom * 1.28); };
  document.getElementById('zoomOutBtn').onclick = () => { state.cam.zoom = Math.max(0.55, state.cam.zoom / 1.28); };
  document.getElementById('zoomResetBtn').onclick = () => flyTo(0, 0, 1.0);

  document.getElementById('openAnalyzeModalBtn').onclick = () => {
    modal.hidden = false;
    document.getElementById('youtubeUrlInput').focus();
  };
  document.getElementById('closeAnalyzeModalBtn').onclick = () => { modal.hidden = true; };

  document.getElementById('startAnalyzeBtn').onclick = () => {
    const url = document.getElementById('youtubeUrlInput').value.trim();
    if (!url) return;
    const expected_genre_id = document.getElementById('modalExpectedGenre')?.value || null;
    const playlist_limit = Number(document.getElementById('modalPlaylistLimit')?.value || 10);
    triggerAnalyzeJob({ url, expected_genre_id, playlist_limit });
  };

  window.addEventListener('resize', resizeCanvas);
  resizeCanvas();
  loadBootstrap().then(() => {
    requestAnimationFrame(drawAtlas);
  });
})();
