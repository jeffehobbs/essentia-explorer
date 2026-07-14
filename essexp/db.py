"""SQLite storage for Essentia analysis.

Two tables:
  tracks   - one row per file. Holds file bookkeeping plus a denormalized set of
             "headline" scalar/string descriptors flattened into columns so the
             explorer can run fast SQL (bpm, key, loudness, timbre means, tags).
  features - one row per track holding the *complete* Essentia pool as gzipped
             JSON, so nothing Essentia derives is ever lost (arrays, matrices,
             histograms, all stats). Later phases decide what to promote.
"""
import gzip
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import config

# (column, sqlite_type, essentia_descriptor_key)
# For tag_* keys the value is a list in the pool and gets joined with "; ".
HEADLINE = [
    # audio properties
    ("duration",              "REAL",    "metadata.audio_properties.length"),
    ("codec",                 "TEXT",    "metadata.audio_properties.codec"),
    ("bit_rate",              "REAL",    "metadata.audio_properties.bit_rate"),
    ("sample_rate",           "REAL",    "metadata.audio_properties.sample_rate"),
    ("channels",              "INTEGER", "metadata.audio_properties.number_channels"),
    ("lossless",              "INTEGER", "metadata.audio_properties.lossless"),
    ("replay_gain",           "REAL",    "metadata.audio_properties.replay_gain"),
    # tags (lists in the pool)
    ("tag_artist",            "TEXT",    "metadata.tags.artist"),
    ("tag_album",             "TEXT",    "metadata.tags.album"),
    ("tag_title",             "TEXT",    "metadata.tags.title"),
    ("tag_genre",             "TEXT",    "metadata.tags.genre"),
    ("tag_date",              "TEXT",    "metadata.tags.date"),
    ("tag_tracknumber",       "TEXT",    "metadata.tags.tracknumber"),
    # rhythm
    ("bpm",                   "REAL",    "rhythm.bpm"),
    ("danceability",          "REAL",    "rhythm.danceability"),
    ("onset_rate",            "REAL",    "rhythm.onset_rate"),
    ("beats_count",           "INTEGER", "rhythm.beats_count"),
    ("bpm_first_peak",        "REAL",    "rhythm.bpm_histogram_first_peak_bpm"),
    ("bpm_second_peak",       "REAL",    "rhythm.bpm_histogram_second_peak_bpm"),
    # tonal / key
    ("key_edma",              "TEXT",    "tonal.key_edma.key"),
    ("key_edma_scale",        "TEXT",    "tonal.key_edma.scale"),
    ("key_edma_strength",     "REAL",    "tonal.key_edma.strength"),
    ("key_krumhansl",         "TEXT",    "tonal.key_krumhansl.key"),
    ("key_krumhansl_scale",   "TEXT",    "tonal.key_krumhansl.scale"),
    ("key_krumhansl_strength","REAL",    "tonal.key_krumhansl.strength"),
    ("key_temperley",         "TEXT",    "tonal.key_temperley.key"),
    ("key_temperley_scale",   "TEXT",    "tonal.key_temperley.scale"),
    ("key_temperley_strength","REAL",    "tonal.key_temperley.strength"),
    ("chords_key",            "TEXT",    "tonal.chords_key"),
    ("chords_scale",          "TEXT",    "tonal.chords_scale"),
    ("chords_changes_rate",   "REAL",    "tonal.chords_changes_rate"),
    ("tuning_frequency",      "REAL",    "tonal.tuning_frequency"),
    ("tuning_eqtemp_dev",     "REAL",    "tonal.tuning_equal_tempered_deviation"),
    # loudness / dynamics
    ("loudness_integrated",   "REAL",    "lowlevel.loudness_ebu128.integrated"),
    ("loudness_range",        "REAL",    "lowlevel.loudness_ebu128.loudness_range"),
    ("average_loudness",      "REAL",    "lowlevel.average_loudness"),
    ("dynamic_complexity",    "REAL",    "lowlevel.dynamic_complexity"),
    # timbre / spectral (frame means)
    ("spectral_centroid",     "REAL",    "lowlevel.spectral_centroid.mean"),
    ("spectral_energy",       "REAL",    "lowlevel.spectral_energy.mean"),
    ("spectral_complexity",   "REAL",    "lowlevel.spectral_complexity.mean"),
    ("spectral_entropy",      "REAL",    "lowlevel.spectral_entropy.mean"),
    ("spectral_flux",         "REAL",    "lowlevel.spectral_flux.mean"),
    ("spectral_rolloff",      "REAL",    "lowlevel.spectral_rolloff.mean"),
    ("dissonance",            "REAL",    "lowlevel.dissonance.mean"),
    ("pitch_salience",        "REAL",    "lowlevel.pitch_salience.mean"),
    ("zerocrossingrate",      "REAL",    "lowlevel.zerocrossingrate.mean"),
    ("hfc",                   "REAL",    "lowlevel.hfc.mean"),
]

_TAG_KEYS = {k for _, _, k in HEADLINE if k.startswith("metadata.tags.")}

_BOOKKEEPING_COLS = """
    id             INTEGER PRIMARY KEY,
    path           TEXT UNIQUE NOT NULL,
    rel_path       TEXT,
    file_size      INTEGER,
    file_mtime     REAL,
    status         TEXT NOT NULL DEFAULT 'pending',   -- ok | error
    error          TEXT,
    indexed_at     TEXT,
    analysis_seconds  REAL,
    essentia_version  TEXT,
    extractor_version TEXT,
    md5_encoded    TEXT
"""


def _schema_sql() -> str:
    cols = [line.strip().rstrip(",") for line in _BOOKKEEPING_COLS.strip().splitlines()]
    for name, typ, _ in HEADLINE:
        cols.append(f"{name} {typ}")
    tracks = "CREATE TABLE IF NOT EXISTS tracks (\n  " + ",\n  ".join(cols) + "\n);"
    return "\n".join([
        tracks,
        "CREATE TABLE IF NOT EXISTS features ("
        " track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,"
        " json_gz BLOB NOT NULL);",
        "CREATE INDEX IF NOT EXISTS idx_tracks_status ON tracks(status);",
        "CREATE INDEX IF NOT EXISTS idx_tracks_artist ON tracks(tag_artist);",
        "CREATE INDEX IF NOT EXISTS idx_tracks_bpm ON tracks(bpm);",
        "CREATE INDEX IF NOT EXISTS idx_tracks_key ON tracks(key_edma);",
    ])


_LOOPS_SQL = """
CREATE TABLE IF NOT EXISTS loops (
    id            INTEGER PRIMARY KEY,
    track_id      INTEGER REFERENCES tracks(id) ON DELETE CASCADE,
    rel_path      TEXT,
    start_s       REAL,
    end_s         REAL,
    duration_s    REAL,
    bars          INTEGER,
    beats         INTEGER,
    bpm           REAL,
    key           TEXT,
    key_scale     TEXT,
    camelot       TEXT,
    loop_type     TEXT,
    loopability   REAL,
    tempo_stability REAL,
    homogeneity   REAL,
    seam          REAL,
    rms           REAL,
    stem          TEXT,
    wav_path      TEXT,
    created_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_loops_track ON loops(track_id);
CREATE INDEX IF NOT EXISTS idx_loops_bpm ON loops(bpm);
CREATE INDEX IF NOT EXISTS idx_loops_type ON loops(loop_type);
"""


def init_loops_schema(con: sqlite3.Connection) -> None:
    con.executescript(_LOOPS_SQL)
    # migrate older DBs that predate the `stem` column
    cols = {r["name"] for r in con.execute("PRAGMA table_info(loops)")}
    if "stem" not in cols:
        con.execute("ALTER TABLE loops ADD COLUMN stem TEXT")
    con.commit()


def insert_loop(con, **kw) -> int:
    kw["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cols = list(kw)
    cur = con.execute(
        f"INSERT INTO loops ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
        [kw[c] for c in cols],
    )
    con.commit()
    return cur.lastrowid


def connect(db_path: Path = None) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path or config.DB_PATH), timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA foreign_keys=ON;")
    con.execute("PRAGMA synchronous=NORMAL;")
    return con


def init_schema(con: sqlite3.Connection) -> None:
    con.executescript(_schema_sql())
    con.commit()


def indexed_paths(con: sqlite3.Connection) -> dict:
    """Return {path: (file_size, file_mtime, status)} for everything already recorded."""
    cur = con.execute("SELECT path, file_size, file_mtime, status FROM tracks")
    return {r["path"]: (r["file_size"], r["file_mtime"], r["status"]) for r in cur}


def _headline_row(flat: dict) -> dict:
    """Pull the flattened headline columns out of the full descriptor dict."""
    row = {}
    for name, _typ, key in HEADLINE:
        v = flat.get(key)
        if key in _TAG_KEYS:
            if isinstance(v, (list, tuple)):
                v = "; ".join(str(x) for x in v) if v else None
            elif v is not None:
                v = str(v)
        row[name] = v
    return row


def upsert_ok(con, *, path, rel_path, file_size, file_mtime,
              analysis_seconds, flat: dict) -> None:
    """Insert/replace an analyzed track plus its full feature JSON."""
    meta = _headline_row(flat)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cols = ["path", "rel_path", "file_size", "file_mtime", "status", "error",
            "indexed_at", "analysis_seconds", "essentia_version",
            "extractor_version", "md5_encoded"] + [c for c, _, _ in HEADLINE]
    vals = [path, rel_path, file_size, file_mtime, "ok", None,
            now, analysis_seconds,
            flat.get("metadata.version.essentia"),
            flat.get("metadata.version.extractor"),
            flat.get("metadata.audio_properties.md5_encoded")] + \
           [meta[c] for c, _, _ in HEADLINE]
    placeholders = ",".join("?" * len(cols))
    cur = con.execute(
        f"INSERT INTO tracks ({','.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT(path) DO UPDATE SET " +
        ",".join(f"{c}=excluded.{c}" for c in cols if c != "path"),
        vals,
    )
    track_id = con.execute("SELECT id FROM tracks WHERE path=?", (path,)).fetchone()["id"]
    blob = gzip.compress(json.dumps(flat, separators=(",", ":")).encode("utf-8"))
    con.execute(
        "INSERT INTO features (track_id, json_gz) VALUES (?, ?) "
        "ON CONFLICT(track_id) DO UPDATE SET json_gz=excluded.json_gz",
        (track_id, blob),
    )
    con.commit()


def upsert_error(con, *, path, rel_path, file_size, file_mtime, error: str) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con.execute(
        "INSERT INTO tracks (path, rel_path, file_size, file_mtime, status, error, indexed_at) "
        "VALUES (?,?,?,?,'error',?,?) "
        "ON CONFLICT(path) DO UPDATE SET status='error', error=excluded.error, "
        "indexed_at=excluded.indexed_at, file_size=excluded.file_size, "
        "file_mtime=excluded.file_mtime",
        (path, rel_path, file_size, file_mtime, error[:2000], now),
    )
    con.commit()


def load_features(con, track_id: int) -> dict:
    """Decompress and return the full descriptor dict for a track."""
    row = con.execute("SELECT json_gz FROM features WHERE track_id=?", (track_id,)).fetchone()
    if not row:
        return {}
    return json.loads(gzip.decompress(row["json_gz"]).decode("utf-8"))
