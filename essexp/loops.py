"""MVP loop extraction.

Turns indexed tracks into a library of beat-aligned loops:

  1. Read the beat grid (`rhythm.beats_position`) already stored in the DB.
  2. Estimate the downbeat phase from per-beat energy.
  3. Enumerate N-bar candidate windows on the grid.
  4. Score each for "loopability" (tempo stability + internal homogeneity +
     seamless wrap) from frame-wise MFCC/energy computed once per track.
  5. Greedily keep the top non-overlapping windows, classify, render with
     ffmpeg, and record in the `loops` table.

Analysis is mono (Essentia); rendered loops are cut from the original file so
they keep their stereo/quality.
"""
import math
import os
import re
import subprocess

from . import config, db

LOOPS_DIR = config.DATA_DIR / "loops"

CAMELOT_MAJOR = {'C':'8B','C#':'3B','Db':'3B','D':'10B','D#':'5B','Eb':'5B','E':'12B',
                 'F':'7B','F#':'2B','Gb':'2B','G':'9B','G#':'4B','Ab':'4B','A':'11B',
                 'A#':'6B','Bb':'6B','B':'1B'}
CAMELOT_MINOR = {'A':'8A','A#':'3A','Bb':'3A','B':'10A','C':'5A','C#':'12A','Db':'12A',
                 'D':'7A','D#':'2A','Eb':'2A','E':'9A','F':'4A','F#':'11A','Gb':'11A',
                 'G':'6A','G#':'1A','Ab':'1A'}
BEATS_PER_BAR = 4  # MVP assumes 4/4


def camelot(key, scale):
    if not key:
        return None
    table = CAMELOT_MINOR if (scale or "").startswith("min") else CAMELOT_MAJOR
    return table.get(key)


def _frame_features(path, hpss_stem=None):
    """Frame-wise MFCC / spectral centroid / energy for a whole track (mono, 44.1k).

    If `hpss_stem` is set ('drums'/'perc' or 'harmonic'/'harm'), the mono audio is
    HPSS-separated first, so framing/scoring/gating run on that isolated layer.
    Returns (times, mfcc[nframes,13], centroid[nframes], energy[nframes], audio, sr).
    """
    import numpy as np
    import essentia.standard as es

    sr = 44100
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(2)
    try:
        os.dup2(devnull, 2)
        audio = es.MonoLoader(filename=path, sampleRate=sr)()
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)

    if hpss_stem:
        import librosa
        H, P = librosa.effects.hpss(audio, margin=2.0)
        audio = P if hpss_stem in ("drums", "perc", "percussive") else H

    fsize, hop = 2048, 1024
    w = es.Windowing(type="hann")
    spec = es.Spectrum()
    mfcc = es.MFCC(numberCoefficients=13)
    centroid = es.Centroid(range=sr / 2)
    energy = es.Energy()

    times, mfccs, cents, energies = [], [], [], []
    for i, frame in enumerate(es.FrameGenerator(audio, frameSize=fsize, hopSize=hop,
                                                startFromZero=True)):
        s = spec(w(frame))
        _bands, coeffs = mfcc(s)
        mfccs.append(coeffs)
        cents.append(centroid(s))
        energies.append(energy(frame))
        times.append((i * hop + fsize / 2) / sr)
    return (np.array(times), np.array(mfccs), np.array(cents),
            np.array(energies), audio, sr)


def _frame_energy(path, sr=44100):
    """Cheap per-frame energy of the full mix (for a stem-prominence reference)."""
    import numpy as np
    import essentia.standard as es
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(2)
    try:
        os.dup2(devnull, 2)
        audio = es.MonoLoader(filename=path, sampleRate=sr)()
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)
    energy = es.Energy()
    return np.array([energy(f) for f in es.FrameGenerator(
        audio, frameSize=2048, hopSize=1024, startFromZero=True)])


def _pick_phase(beats, times, energies):
    """Choose the downbeat phase (0..3) whose bar-starts are, on average, loudest."""
    import numpy as np
    if len(beats) < BEATS_PER_BAR * 2:
        return 0
    idx = np.searchsorted(times, beats)
    idx = np.clip(idx, 0, len(energies) - 1)
    be = energies[idx]
    best_p, best_score = 0, -1.0
    for p in range(BEATS_PER_BAR):
        downs = be[p::BEATS_PER_BAR]
        score = float(np.mean(downs)) if len(downs) else 0.0
        if score > best_score:
            best_p, best_score = p, score
    return best_p


# Relative weights of the three components in the final loopability score.
# Seamlessness of the wrap matters most for a loop, then internal consistency,
# then tempo steadiness.
W_SEAM, W_HOMO, W_TEMPO = 0.45, 0.35, 0.20


def _window_metrics(t0, t1, beat_slice, times, mfccs, energies):
    """Return raw metrics for one window (lower cv/disp/seam_dist = better),
    or None if the window has too little frame data.

    dict(cv, disp, seam_dist, rms)
    """
    import numpy as np
    iois = np.diff(beat_slice)
    cv = float(np.std(iois) / np.mean(iois)) if len(iois) and np.mean(iois) else 1.0

    fmask = (times >= t0) & (times < t1)
    fr = mfccs[fmask]
    en = energies[fmask]
    if len(fr) < 6:
        return None

    # internal homogeneity: how little the timbre drifts across the window
    # (drop coeff 0 = overall energy; that is captured by rms)
    disp = float(np.mean(np.std(fr[:, 1:], axis=0)))

    # seamless wrap: the timbre right at the end should match right at the start.
    # Use a few frames at each edge (~70 ms) so we measure the actual splice.
    k = max(2, min(4, len(fr) // 4))
    seam_dist = float(np.linalg.norm(fr[:k, 1:].mean(axis=0) - fr[-k:, 1:].mean(axis=0)))

    rms = float(math.sqrt(max(0.0, np.mean(en))))
    return {"cv": cv, "disp": disp, "seam_dist": seam_dist, "rms": rms}


def _normalize_scores(cands):
    """Turn each candidate's raw metrics into 0..1 components (1 = best in this
    track) via min-max, then a weighted loopability. Mutates candidates in place.

    Normalizing *per track* is the key fix: the raw seam/homogeneity distances
    live on a totally different scale than tempo cv, so a fixed formula let tempo
    dominate. Ranking each metric relative to the track's own spread lets a
    genuinely seamless window actually win.
    """
    def inv_norm(vals):
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            return [1.0] * len(vals)     # all equal -> non-discriminating
        return [(hi - v) / (hi - lo) for v in vals]   # lower raw -> higher score

    seam_n = inv_norm([c["m"]["seam_dist"] for c in cands])
    homo_n = inv_norm([c["m"]["disp"] for c in cands])
    tempo_n = inv_norm([c["m"]["cv"] for c in cands])
    for c, s, h, t in zip(cands, seam_n, homo_n, tempo_n):
        c["seam"], c["homo"], c["tempo"] = s, h, t
        c["score"] = W_SEAM * s + W_HOMO * h + W_TEMPO * t


def _classify(audio, sr, t0, t1, centroid_mean, key_strength):
    """Coarse loop type from onset density, brightness, and track tonal strength."""
    import numpy as np
    import essentia.standard as es
    seg = audio[int(t0 * sr):int(t1 * sr)]
    onset_rate = 0.0
    if len(seg) > sr // 2:
        try:
            _onsets, onset_rate = es.OnsetRate()(seg.astype(np.float32))
        except Exception:
            onset_rate = 0.0
    if onset_rate > 4.0 and (key_strength or 0) < 0.55:
        return "drum"
    if centroid_mean < 700:
        return "bass"
    if (key_strength or 0) >= 0.55:
        return "melodic"
    return "full"


def _sanitize(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s or "")[:40]


def _read_wav_i16(path):
    import numpy as np
    import wave
    with wave.open(str(path), "rb") as w:
        nch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    return a.reshape(-1, nch), nch


def _write_wav_i16(path, samples, sr=44100):
    import numpy as np
    import wave
    s = np.clip(np.rint(samples), -32768, 32767).astype("<i2")
    nch = s.shape[1] if s.ndim > 1 else 1
    with wave.open(str(path), "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(s.tobytes())


def _decode_segment(src, start, dur, sr):
    """ffmpeg-decode [start, start+dur] of src to a float stereo array (n, 2)."""
    import os
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", dir=str(config.DATA_DIR),
                                      delete=False)
    tmp.close()
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}",
                        "-i", src, "-t", f"{dur:.3f}", "-ar", str(sr), "-ac", "2",
                        "-sample_fmt", "s16", tmp.name], check=True)
        a, _nch = _read_wav_i16(tmp.name)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    return a


def _apply_hpss(a, stem, margin=2.0):
    """Split each channel with median-filtering HPSS, keep one component.

    stem: 'drums'/'perc' -> percussive layer, 'harmonic'/'harm' -> harmonic.
    Higher margin = more aggressive separation (less bleed, thinner residual).
    """
    import numpy as np
    import librosa
    want_perc = stem in ("drums", "perc", "percussive")
    out = np.empty_like(a)
    for ch in range(a.shape[1]):
        y = (a[:, ch] / 32768.0).astype(np.float32)
        H, P = librosa.effects.hpss(y, margin=margin)
        out[:, ch] = (P if want_perc else H) * 32768.0
    return out


def _wrap_write(a, L, c, out_path, sr):
    """Equal-power seamless-wrap crossfade over `a` (samples from loop start),
    then write L samples. `a` should include c post-roll samples past L."""
    import numpy as np
    c = min(c, L // 4, max(0, a.shape[0] - L))
    if a.shape[0] < L or c < 1:            # too short for a wrap: plain cut
        _write_wav_i16(out_path, a[:L] if a.shape[0] >= L else a, sr)
        return
    body = a[:L].copy()
    postroll = a[L:L + c]
    fin = np.sqrt(np.linspace(0.0, 1.0, c, dtype=np.float32))[:, None]
    fout = np.sqrt(np.linspace(1.0, 0.0, c, dtype=np.float32))[:, None]
    body[:c] = body[:c] * fin + postroll * fout
    _write_wav_i16(out_path, body, sr)


STEMS_DIR = config.DATA_DIR / "stems"
# Which sources each Demucs model produces.
_MODEL_SOURCES = {
    "htdemucs":     ("drums", "bass", "vocals", "other"),
    "htdemucs_ft":  ("drums", "bass", "vocals", "other"),
    "hdemucs_mmi":  ("drums", "bass", "vocals", "other"),
    "htdemucs_6s":  ("drums", "bass", "vocals", "other", "guitar", "piano"),
}
DEMUCS_STEMS = ("drums", "bass", "vocals", "other", "guitar", "piano")  # union
HPSS_STEMS = ("drums", "harmonic")
_SEPARATORS = {}


def demucs_model_for(stem, demucs_model="auto"):
    """Pick the Demucs model. `auto` uses the 6-source model only when needed
    (guitar/piano), else the faster/cleaner 4-source default."""
    if demucs_model != "auto":
        return demucs_model
    return "htdemucs_6s" if stem in ("guitar", "piano") else "htdemucs"


def _get_separator(model):
    """Lazily build (and cache) a Demucs Separator per model (MPS if available)."""
    sep = _SEPARATORS.get(model)
    if sep is None:
        import torch
        from demucs.api import Separator
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"    loading Demucs {model} on {dev} ...", flush=True)
        sep = _SEPARATORS[model] = Separator(model=model, device=dev)
    return sep


def _demucs_stems(src, track_id, model):
    """Separate a track into `model`'s stems (cached under
    data/stems/<id>/<model>/). Returns {name: wav_path}, reusing cache if present."""
    from demucs.api import save_audio
    names = _MODEL_SOURCES.get(model, ("drums", "bass", "vocals", "other"))
    d = STEMS_DIR / str(track_id) / model
    paths = {n: d / f"{n}.wav" for n in names}
    if all(p.exists() for p in paths.values()):
        return paths
    d.mkdir(parents=True, exist_ok=True)
    sep = _get_separator(model)
    _origin, stems = sep.separate_audio_file(src)
    for n, tensor in stems.items():
        save_audio(tensor, str((d / f"{n}.wav")), samplerate=sep.samplerate)
    return {n: d / f"{n}.wav" for n in stems}


def resolve_engine(stem, sep):
    """Map (stem, sep) to a separation engine, or raise on an invalid combo."""
    if stem == "full":
        return "none"
    if sep == "hpss":
        if stem not in HPSS_STEMS:
            raise ValueError(f"HPSS supports {HPSS_STEMS}, not '{stem}'")
        return "hpss"
    if sep == "demucs":
        if stem not in DEMUCS_STEMS:
            raise ValueError(f"Demucs supports {DEMUCS_STEMS}, not '{stem}'")
        return "demucs"
    # auto: harmonic only exists in HPSS; everything else prefers Demucs quality
    return "hpss" if stem == "harmonic" else "demucs"


def _render(src, t0, dur, out_path, xfade_s=0.025, sr=44100, stem="full",
            hpss_margin=2.0):
    """Render a loop that wraps seamlessly.

    Decodes the loop plus a short "post-roll" (the audio that naturally follows
    the loop end) and equal-power crossfades it over the loop's head so the wrap
    has no waveform step. `stem` optionally isolates a source via HPSS:
    'full' (default), 'drums'/'perc', or 'harmonic'/'harm'. Set xfade_s=0 for a
    hard cut.
    """
    L = int(round(dur * sr))
    c = int(round(xfade_s * sr))

    if stem == "full":
        if xfade_s <= 0:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0:.3f}",
                            "-i", src, "-t", f"{dur:.3f}", "-ar", str(sr), "-ac", "2",
                            "-sample_fmt", "s16", str(out_path)], check=True)
            return
        a = _decode_segment(src, t0, dur + xfade_s + 0.05, sr)
        _wrap_write(a, L, c, out_path, sr)
        return

    # HPSS stem: decode with padding on both sides so median filtering has context
    pad = 0.5
    pb = min(pad, t0)
    a = _decode_segment(src, t0 - pb, pb + dur + xfade_s + pad + 0.05, sr)
    a = _apply_hpss(a, stem, margin=hpss_margin)
    off = int(round(pb * sr))
    _wrap_write(a[off:], L, c, out_path, sr)


def extract_track(con, track, bars=1.0, top=2, min_loopability=0.0, xfade_s=0.025,
                  stem="full", engine="none", demucs_model="auto"):
    """Extract up to `top` non-overlapping loops from one track row. Returns list.

    `bars` may be fractional (0.5 = half a bar, 0.25 = one beat).
    `xfade_s` is the seamless-wrap crossfade length in seconds (0 = hard cut).
    `stem` selects the isolated source; `engine` is 'none'|'hpss'|'demucs'.

    Stem-aware: when a stem is requested, framing/scoring/energy-gating all run on
    the isolated stem, so loop regions are chosen where that stem is actually
    playing (no silent piano loops) and ranked by how clean the stem is there.
    """
    import numpy as np
    step = max(1, round(bars * BEATS_PER_BAR))  # window length in beats
    feats = db.load_features(con, track["id"])
    beats = feats.get("rhythm.beats_position")
    if not beats or len(beats) < step + 1:
        return []
    beats = np.asarray(beats, dtype=float)

    # Resolve the stem source up front so selection sees the isolated audio.
    # Demucs pre-separates the whole track once (cached); HPSS separates in-frame.
    if engine == "demucs":
        model = demucs_model_for(stem, demucs_model)
        stem_path = str(_demucs_stems(track["path"], track["id"], model)[stem])
        frame_src, hpss_stem = stem_path, None
        render_src, render_mode = stem_path, "full"   # stem file already isolated
    elif engine == "hpss":
        frame_src, hpss_stem = track["path"], stem
        render_src, render_mode = track["path"], stem
    else:
        frame_src, hpss_stem = track["path"], None
        render_src, render_mode = track["path"], "full"

    times, mfccs, cents, energies, audio, sr = _frame_features(frame_src, hpss_stem=hpss_stem)
    phase = _pick_phase(beats, times, energies)
    # Energy gate. For the full mix, gate against its own loud percentile. For an
    # isolated stem, gate against the FULL MIX's loud percentile, so a window only
    # qualifies where the stem is genuinely *prominent* — this drops piano rests
    # and skips piano-sparse tracks entirely instead of forcing out silent loops.
    if engine == "none":
        ref = float(np.sqrt(np.percentile(energies, 90))) if len(energies) else 0.0
        gate = 0.15 * ref
    else:
        full_e = _frame_energy(track["path"])
        ref = float(np.sqrt(np.percentile(full_e, 90))) if len(full_e) else 0.0
        gate = 0.10 * ref

    candidates = []
    start = phase
    while start + step < len(beats):
        t0, t1 = float(beats[start]), float(beats[start + step])
        m = _window_metrics(t0, t1, beats[start:start + step + 1],
                            times, mfccs, energies)
        if m is not None and m["rms"] >= gate:
            candidates.append({"t0": t0, "t1": t1, "m": m})
        start += step  # non-overlapping bar-aligned windows

    if not candidates:
        return []
    _normalize_scores(candidates)                     # per-track normalization
    candidates = [c for c in candidates if c["score"] >= min_loopability]
    candidates.sort(key=lambda c: c["score"], reverse=True)

    LOOPS_DIR.mkdir(parents=True, exist_ok=True)
    key, scale = track["key_edma"], track["key_edma_scale"]
    bpm = track["bpm"] or 0.0
    made = []
    for c in candidates[:top]:
        dur = c["t1"] - c["t0"]
        cseg = cents[(times >= c["t0"]) & (times < c["t1"])]
        cmean = float(np.mean(cseg)) if len(cseg) else 0.0  # already in Hz (range=sr/2)
        ltype = _classify(audio, sr, c["t0"], c["t1"], cmean,
                          track["key_edma_strength"])
        stem_tag = "" if stem == "full" else f"_{stem}"
        fname = (f"{track['id']:05d}_{bpm:03.0f}bpm_{bars:g}bar_"
                 f"{_sanitize((key or '') + (scale or '')[:3])}_{ltype}{stem_tag}_"
                 f"{c['t0']:04.0f}s.wav")
        out = LOOPS_DIR / fname
        _render(render_src, c["t0"], dur, out, xfade_s=xfade_s, stem=render_mode)
        loop_id = db.insert_loop(
            con, track_id=track["id"], rel_path=track["rel_path"],
            start_s=round(c["t0"], 3), end_s=round(c["t1"], 3),
            duration_s=round(dur, 3), bars=bars, beats=step,
            bpm=track["bpm"], key=key, key_scale=scale, camelot=camelot(key, scale),
            loop_type=ltype, loopability=round(c["score"], 4),
            tempo_stability=round(c["tempo"], 4), homogeneity=round(c["homo"], 4),
            seam=round(c["seam"], 4), rms=round(c["m"]["rms"], 5), stem=stem,
            wav_path=str(out))
        made.append((loop_id, out, ltype, c["score"]))
    return made


def extract(limit=8, bars=4, top=2, artist=None, min_loopability=0.0, xfade_ms=25.0,
            stem="full", sep="auto", demucs_model="auto"):
    con = db.connect()
    db.init_loops_schema(con)
    engine = resolve_engine(stem, sep)
    where = "status='ok'"
    params = []
    if artist:
        where += " AND tag_artist LIKE ?"
        params.append(f"%{artist}%")
    rows = con.execute(
        f"SELECT * FROM tracks WHERE {where} ORDER BY id LIMIT ?",
        params + [limit]).fetchall()
    print(f"Extracting up to {top} x {bars:g}-bar loops from {len(rows)} tracks "
          f"(seam crossfade {xfade_ms:g}ms, stem={stem}, engine={engine}) -> {LOOPS_DIR}")
    total = 0
    for r in rows:
        try:
            made = extract_track(con, r, bars=bars, top=top,
                                 min_loopability=min_loopability,
                                 xfade_s=xfade_ms / 1000.0, stem=stem, engine=engine,
                                 demucs_model=demucs_model)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {r['rel_path']}: {type(e).__name__}: {e}")
            continue
        for loop_id, out, ltype, score in made:
            total += 1
            print(f"  [{loop_id}] {os.path.basename(out)}  "
                  f"type={ltype} loopability={score:.3f}")
    print(f"\n{total} loops written. Play a folder-full with:  open {LOOPS_DIR}")
    con.close()
    return total
