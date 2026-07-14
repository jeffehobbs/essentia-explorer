# Essentia Explorer

Point it at **your own** music collection, and it uses
[Essentia](https://github.com/MTG/essentia) to analyze every track, store
**everything** Essentia derives in a local SQLite database (analysis is done
once, queried forever), and let you explore it — including a shareable PDF
profile of the whole library, a beat-aligned loop extractor, and optional neural
stem separation and MIDI transcription.

- **Per track:** ~585 descriptors (BPM, three key algorithms, chords, EBU-128
  loudness, MFCC/HPCP, dozens of spectral/timbre features, embedded tags) in
  ~4 s single-threaded.
- **Storage:** local `data/essentia.db` (SQLite, WAL). Portable, no server.
- **Scale:** happily handles tens of thousands of tracks — the indexer is
  parallel, resumable, and tolerant of files that crash the decoder.

## Setup

```bash
git clone https://github.com/jeffehobbs/essentia-explorer.git
cd essentia-explorer
python3.12 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

**Apple Silicon / macOS note:** Essentia has no *general* arm64 wheels on PyPI,
so `requirements.txt` pins `2.1b6.dev1389`, a dev build that ships
cp310–cp313 macOS arm64 wheels (no Docker, no source build). On Linux/Intel,
that pin also resolves, or you can relax it to a build for your platform.

Point the tool at your collection with `ESSEXP_MUSIC_ROOT` (defaults to
`/Volumes/music`):

```bash
export ESSEXP_MUSIC_ROOT="/path/to/your/music"
```

## Usage

```bash
# Index the whole collection (parallel, resumable — safe to Ctrl-C and re-run)
./.venv/bin/python -m essexp index

# Options
./.venv/bin/python -m essexp index --limit 500 --workers 12 --retry-errors

# Explore
./.venv/bin/python -m essexp stats                     # collection summary
./.venv/bin/python -m essexp show 42 --full            # one track, full pool
./.venv/bin/python -m essexp search --key A --min-bpm 120 --max-bpm 130
./.venv/bin/python -m essexp search --sql "danceability > 1.4 AND chords_scale='minor'"
./.venv/bin/python -m essexp catalog                   # every descriptor produced
./.venv/bin/python -m essexp profile                   # shareable full-library PDF infographic
```

`profile` (needs `matplotlib`) renders a dark 9-page PDF to `data/library_profile.pdf`:
hero stats, tempo, harmony (keys/modes), loudness & dynamics, energy/timbre, top
artists, genres, an era timeline (incl. the "loudness war"), and a superlatives
page. Colors follow the dataviz method (validated dark categorical palette).

Environment overrides: `ESSEXP_MUSIC_ROOT`, `ESSEXP_DB`, `ESSEXP_WORKERS`,
`ESSEXP_TIMEOUT`.

## Data model

Two tables (`essexp/db.py`):

- **`tracks`** — one row per file. File bookkeeping (path, size, mtime, status,
  errors) plus ~45 *denormalized headline* columns flattened out of the pool for
  fast SQL: bpm, danceability, three key-detection algorithms (edma / krumhansl /
  temperley), chords, EBU-128 integrated loudness (LUFS), tuning, and a spread of
  spectral/timbre means. Tag metadata (artist/album/title/genre/date) too.
- **`features`** — one row per track: the **complete** Essentia pool as gzipped
  JSON (`json_gz`). Nothing is discarded — arrays (barkbands, MFCC/GFCC,
  HPCP, mel128), covariance matrices, BPM & chord histograms, and every
  mean/stdev/dmean/dvar statistic. Read it back with `db.load_features(con, id)`.

## Design notes / resumability

- Workers (separate processes) run Essentia; the **main process is the only
  SQLite writer** and commits after every file. Interrupt or crash → just re-run;
  it diffs the share against the DB (by path + size + mtime) and continues.
- **Segfault-tolerant.** Essentia is C++ and *hard-crashes* (SIGSEGV via bundled
  FFmpeg) on some malformed files — uncatchable in Python. Rather than a
  `ProcessPoolExecutor` (one dead worker poisons the whole pool), the runner uses
  persistent workers with explicit per-file assignment: when a worker is killed,
  the parent knows exactly which file did it, records that one file as a
  `segfault` error, respawns the worker, and keeps going. The full collection
  finishes in one pass regardless of poison files.
- Per-file timeout (SIGALRM) and ordinary decode errors are captured as `error`
  rows too (`--retry-errors` to retry later).
- **Scan cache.** The SMB directory walk is slow (minutes for ~22k files), so the
  file list is cached to `data/scan_cache.json` for 6h and reused on resume;
  `--rescan` forces a fresh walk to pick up added/removed files.
- Tune `--workers` to the NAS: sustained parallel SMB reads can overwhelm a
  fragile server — **≤6 workers** is the safe range for this collection.

## What Essentia gives us (feeds Phase 2 planning)

Grouped families available per track (see `essexp catalog` for the full list):

| Family | Examples |
| --- | --- |
| `rhythm` | bpm, beats position/count, danceability, onset rate, BPM histogram, beats-loudness |
| `tonal` | key (3 algorithms) + scale + strength, chords key/scale/histogram, HPCP, tuning |
| `lowlevel` | MFCC/GFCC, mel/bark/erb bands, spectral centroid/entropy/flux/rolloff/contrast, dissonance, ZCR, pitch salience, dynamic complexity, EBU-128 loudness |
| `metadata` | codec, bitrate, sample rate, channels, replay gain, md5, embedded tags |

## Phase 2 (in progress): loop library

Turn indexed tracks into beat-aligned, tagged, seamless loops — no re-indexing,
because the beat grid (`rhythm.beats_position`) is already in the DB.

```bash
./.venv/bin/python -m essexp loops extract --limit 24 --top 2 --bars 1
./.venv/bin/python -m essexp loops extract --artist "DJ Shadow" --stem drums   # isolated drum stems
./.venv/bin/python -m essexp loops list --type drum --min-bpm 100 --max-bpm 130
./.venv/bin/python -m essexp loops list --stem drums
open data/loops        # audition the rendered WAVs
```

**Seamless wrap:** loops are rendered with a 25 ms equal-power crossfade of the
post-roll over the head, so they loop without a click (`--xfade MS`, 0 = hard cut).

**Stem isolation** (`--stem` + `--sep`):

- `--stem full|drums|bass|vocals|other|guitar|piano|harmonic`
- `--sep auto|demucs|hpss` — separation engine.
- `--demucs-model auto|htdemucs|htdemucs_ft|htdemucs_6s` — model. `auto` uses the
  6-source `htdemucs_6s` when you ask for **guitar**/**piano**, else the 4-source
  `htdemucs`. (Anything not in drums/bass/vocals/guitar/piano — strings, brass,
  synth — stays in the catch-all `other` stem.)
  - **Demucs** (neural): clean drums/bass/vocals/other (+guitar/piano on 6s). The
    whole track is separated **once** and cached under
    `data/stems/<track_id>/<model>/`, then loops are cut from the chosen stem.
    ~23 s/track on Apple MPS. This is the quality option.
  - **HPSS** (librosa median filtering): fast harmonic/percussive split, but the
    percussive side is audibly "whooshy" (spectral-mask artifact). Good for quick
    tests; supports `drums`/`harmonic` only.
  - **auto** (default): Demucs for drums/bass/vocals/other, HPSS for harmonic.

```bash
./.venv/bin/python -m essexp loops extract --artist "Cake" --stem drums          # demucs drums (auto)
./.venv/bin/python -m essexp loops extract --artist "Cake" --stem drums --sep hpss  # fast/whooshy
./.venv/bin/python -m essexp loops extract --artist "Cake" --stem bass           # demucs bass line
./.venv/bin/python -m essexp loops extract --artist "Monk" --stem piano          # 6-source: piano stem
```

**Stem-aware selection:** when a stem is requested, candidate framing, scoring,
and the energy gate all run on the *isolated stem*, and the gate is relative to
the *full mix* — so loops are only chosen where the stem is genuinely prominent
(no silent piano loops from a bass/drums break), and piano-sparse tracks yield
no loops rather than forced-out quiet ones.

Because Demucs separation is expensive, it is a *selective* tool (an artist, an
album) — not something to run across the whole 21k collection. Cached stems are
large (~160 MB/track for 4 full-length stereo stems, more for 6-source); delete
`data/stems/` to reclaim.

Pipeline (`essexp/loops.py`): read the beat grid → estimate downbeat phase from
per-beat energy → enumerate N-bar windows → score each on three metrics
(seamless wrap, timbral homogeneity, tempo stability from frame-wise MFCC) →
**normalize each metric per-track** and combine (seam 0.45 / homogeneity 0.35 /
tempo 0.20) → keep top non-overlapping windows → classify
(drum/bass/melodic/full) → render with ffmpeg (stereo, from the original file) →
store in the `loops` table with BPM + key + **Camelot** code for harmonic mixing.

Rendered filenames encode the essentials, e.g.
`03680_090bpm_1bar_Fmin_drum_0202s.wav` = trackid, BPM, length, key, type, source offset.

**Why per-track normalization:** the raw seam/homogeneity distances live on a
totally different scale than tempo cv, so a fixed formula let tempo dominate and
every loop scored ~0.2. Ranking each metric relative to a track's own spread
lets a genuinely seamless window win.

**Next tuning:** downbeat detection assumes 4/4 (picks phase by energy); HPSS for
cleaner drum stems; time-stretch to a canonical BPM; embedding-based
dedup/similarity.

## Phase 2+ ideas (to plan next)

- Similarity / nearest-neighbour over the feature vectors (timbre, tonal).
- A real explorer UI (web or native) with faceted filtering + audio preview.
- Essentia's TensorFlow models (genre, mood, danceability, instrument tags).
- Playlist / set-building by key (Camelot wheel) + BPM + energy.
- Duplicate / near-duplicate detection via `md5_encoded` and feature distance.
