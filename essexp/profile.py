"""Full-library profile → a shareable multi-page PDF infographic.

Reads the analyzed corpus from the DB and renders a dark-themed report:
hero stats, tempo, harmony, loudness/dynamics, energy/timbre, top artists,
genres, an era timeline, and a superlatives page.

Palette + design follow the dataviz method (validated dark categorical set;
sequential single-hue for magnitude; recessive grid; direct labels).
"""
import re
from datetime import date

import numpy as np

from . import db, config

# ---- palette (dark surface, validated) ----
PAGE = "#0d0d0d"       # page plane
SURFACE = "#1a1a19"    # chart surface
INK = "#ffffff"
INK2 = "#c3c2b7"
MUTED = "#898781"
GRID = "#2c2c2a"
AXIS = "#383835"
BLUE = "#3987e5"; AQUA = "#199e70"; YELLOW = "#c98500"; GREEN = "#008300"
VIOLET = "#9085e9"; RED = "#e66767"; MAGENTA = "#d55181"; ORANGE = "#d95926"
CAT = [BLUE, ORANGE, AQUA, VIOLET, YELLOW, MAGENTA, GREEN, RED]

# Essentia's edma key spellings (sharps for C#/F#, flats for Eb/Ab/Bb).
PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _year(s):
    if not s:
        return None
    m = re.search(r"(19|20)\d{2}", str(s))
    return int(m.group()) if m else None


def _load(con):
    cols = ("id,rel_path,tag_artist,tag_album,tag_title,tag_genre,tag_date,duration,"
            "bpm,danceability,key_edma,key_edma_scale,loudness_integrated,"
            "dynamic_complexity,spectral_centroid,dissonance,onset_rate,codec")
    rows = con.execute(
        f"SELECT {cols} FROM tracks WHERE status='ok'").fetchall()
    return rows


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"],
        "figure.facecolor": PAGE, "savefig.facecolor": PAGE,
        "axes.facecolor": SURFACE, "axes.edgecolor": AXIS,
        "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.dpi": 150,
    })
    return plt


def _style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
    ax.grid(False, axis=("x" if grid_axis == "y" else "y"))
    ax.tick_params(length=0, labelsize=8)


def _title(fig, x, y, s, size=15, color=INK, weight="bold", ha="left"):
    fig.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha)


def _footer(fig, page, total):
    fig.text(0.5, 0.028, f"Essentia Explorer  ·  {date.today().isoformat()}",
             ha="center", color=MUTED, fontsize=7.5)
    fig.text(0.94, 0.028, f"{page}/{total}", ha="right", color=MUTED, fontsize=7.5)


def _fmt_int(n):
    return f"{n:,}"


def _hist_ax(ax, vals, bins, rng, color=BLUE, mean=None, median=None):
    n, edges, patches = ax.hist(vals, bins=bins, range=rng, color=color,
                                edgecolor=SURFACE, linewidth=0.8)
    if mean is not None:
        ax.axvline(mean, color=ORANGE, lw=1.6, ls="--")
    if median is not None:
        ax.axvline(median, color=INK2, lw=1.2, ls=":")
    _style(ax)
    return n


def build(out_path=None, png_dir=None):
    out_path = str(out_path or (config.DATA_DIR / "library_profile.pdf"))
    con = db.connect()
    rows = _load(con)
    plt = _setup_mpl()
    from matplotlib.backends.backend_pdf import PdfPages

    # ---- vectors ----
    def col(name, cast=float, keep=lambda v: v is not None):
        out = []
        for r in rows:
            v = r[name]
            if v is None:
                continue
            try:
                cv = cast(v)
            except (TypeError, ValueError):
                continue
            if keep(cv):
                out.append(cv)
        return np.array(out)

    dur = col("duration")
    bpm = col("bpm", keep=lambda v: 20 < v < 250)
    dance = col("danceability")
    lufs = col("loudness_integrated", keep=lambda v: -40 < v < 0)
    centroid = col("spectral_centroid", keep=lambda v: v > 0)
    dync = col("dynamic_complexity")

    total_hours = float(np.nansum([r["duration"] or 0 for r in rows]) / 3600.0)
    n_tracks = len(rows)
    n_artists = len({r["tag_artist"] for r in rows if r["tag_artist"]})
    n_albums = len({r["tag_album"] for r in rows if r["tag_album"]})
    n_genres = len({r["tag_genre"] for r in rows if r["tag_genre"]})

    TOTAL = 9
    with PdfPages(out_path) as pdf:
        if png_dir:
            import os
            os.makedirs(png_dir, exist_ok=True)
            _orig = pdf.savefig
            _c = {"i": 0}
            def _dual(fig, *a, **k):
                _c["i"] += 1
                fig.savefig(os.path.join(png_dir, f"page{_c['i']:02d}.png"), dpi=110)
                return _orig(fig, *a, **k)
            pdf.savefig = _dual
        _cover(plt, pdf, n_tracks, total_hours, n_artists, n_albums, n_genres, TOTAL)
        _tempo(plt, pdf, rows, bpm, TOTAL)
        _harmony(plt, pdf, rows, TOTAL)
        _loudness(plt, pdf, rows, lufs, dync, TOTAL)
        _energy(plt, pdf, rows, dance, centroid, TOTAL)
        _artists(plt, pdf, rows, TOTAL)
        _genres(plt, pdf, rows, TOTAL)
        _era(plt, pdf, rows, TOTAL)
        _superlatives(plt, pdf, con, TOTAL)
        d = pdf.infodict()
        d["Title"] = "A Portrait of a Music Library"
        d["Author"] = "Essentia Explorer"
    con.close()
    return out_path


# ---------- pages ----------

def _cover(plt, pdf, n_tracks, hours, artists, albums, genres, total):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.5, 0.80, "A PORTRAIT OF A", ha="center", color=MUTED,
             fontsize=16, weight="bold")
    fig.text(0.5, 0.735, "MUSIC LIBRARY", ha="center", color=INK,
             fontsize=40, weight="bold")
    fig.text(0.5, 0.69, "every track, heard by a machine — analyzed with Essentia",
             ha="center", color=INK2, fontsize=11, style="italic")

    stats = [(_fmt_int(n_tracks), "tracks"),
             (f"{hours:,.0f}", "hours of music"),
             (f"{hours/24:,.0f}", "days, nonstop"),
             (_fmt_int(artists), "artists"),
             (_fmt_int(albums), "albums")]
    y = 0.50
    xs = [0.5]
    # two rows: big top number (tracks), then a row of four
    fig.text(0.5, 0.55, _fmt_int(n_tracks), ha="center", color=BLUE,
             fontsize=64, weight="bold")
    fig.text(0.5, 0.505, "TRACKS ANALYZED", ha="center", color=INK2,
             fontsize=12, weight="bold")
    quad = [(f"{hours:,.0f}", "hours", BLUE),
            (f"{hours/24:,.0f}", "days nonstop", AQUA),
            (_fmt_int(artists), "artists", VIOLET),
            (_fmt_int(albums), "albums", ORANGE)]
    for i, (num, lab, c) in enumerate(quad):
        x = 0.14 + i * 0.24
        fig.text(x, 0.37, num, ha="center", color=c, fontsize=28, weight="bold")
        fig.text(x, 0.335, lab, ha="center", color=INK2, fontsize=10)
    fig.text(0.5, 0.22, f"{genres:,} distinct genre tags   ·   "
             f"{hours*60/n_tracks:,.1f} min average track length",
             ha="center", color=MUTED, fontsize=10)
    _footer(fig, 1, total)
    pdf.savefig(fig); plt.close(fig)


def _tempo(plt, pdf, rows, bpm, total):
    fig = plt.figure(figsize=(8.5, 11))
    _title(fig, 0.09, 0.93, "TEMPO", size=22)
    _title(fig, 0.09, 0.905, "how fast does the collection move?", size=11,
           color=INK2, weight="normal")
    ax = fig.add_axes([0.09, 0.50, 0.82, 0.34])
    mean, med = float(np.mean(bpm)), float(np.median(bpm))
    _hist_ax(ax, bpm, bins=46, rng=(20, 250), mean=mean, median=med)
    ax.set_xlabel("BPM"); ax.set_ylabel("tracks")
    ax.text(mean + 3, ax.get_ylim()[1] * 0.92, f"mean {mean:.0f}", color=ORANGE, fontsize=8.5)
    ax.text(med + 3, ax.get_ylim()[1] * 0.80, f"median {med:.0f}", color=INK2, fontsize=8.5)

    # tempo zones
    zones = [("Ballad", 0, 90), ("Mid-tempo", 90, 110), ("Uptempo", 110, 130),
             ("Driving", 130, 160), ("Fast", 160, 999)]
    counts = [int(np.sum((bpm >= lo) & (bpm < hi))) for _, lo, hi in zones]
    ax2 = fig.add_axes([0.13, 0.13, 0.78, 0.26])
    ypos = np.arange(len(zones))[::-1]
    ax2.barh(ypos, counts, color=BLUE, edgecolor=SURFACE, height=0.62)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([z for z, _, _ in zones], fontsize=9, color=INK2)
    for yy, c, (_, lo, hi) in zip(ypos, counts, zones):
        rng = f"{lo}–{hi} bpm" if hi < 900 else f"{lo}+ bpm"
        ax2.text(c + max(counts) * 0.012, yy, f"{c:,}   ({rng})",
                 va="center", color=INK, fontsize=8.5)
    ax2.set_xlim(0, max(counts) * 1.22)
    _style(ax2, grid_axis="x")
    ax2.set_xlabel("tracks")
    _title(fig, 0.09, 0.42, "tempo zones", size=12)
    _footer(fig, 2, total)
    pdf.savefig(fig); plt.close(fig)


def _harmony(plt, pdf, rows, total):
    fig = plt.figure(figsize=(8.5, 11))
    _title(fig, 0.09, 0.93, "HARMONY", size=22)
    _title(fig, 0.09, 0.905, "keys & modes across the collection", size=11,
           color=INK2, weight="normal")
    from collections import Counter
    pc = Counter(); modes = Counter(); fullkey = Counter()
    for r in rows:
        k, sc = r["key_edma"], r["key_edma_scale"]
        if k in PITCHES:
            pc[k] += 1
            modes[sc] += 1
            fullkey[f"{k} {sc}"] += 1
    # pitch-class bars
    ax = fig.add_axes([0.09, 0.52, 0.82, 0.33])
    vals = [pc.get(p, 0) for p in PITCHES]
    ax.bar(range(12), vals, color=BLUE, edgecolor=SURFACE, width=0.7)
    ax.set_xticks(range(12)); ax.set_xticklabels(PITCHES, fontsize=9, color=INK2)
    _style(ax); ax.set_ylabel("tracks"); ax.set_xlabel("tonic (root note)")
    _title(fig, 0.09, 0.875, "most common root notes", size=12)

    # major/minor donut
    ax2 = fig.add_axes([0.09, 0.13, 0.34, 0.30])
    maj = modes.get("major", 0); mino = modes.get("minor", 0)
    ax2.pie([maj, mino], colors=[BLUE, ORANGE], startangle=90,
            wedgeprops=dict(width=0.42, edgecolor=PAGE, linewidth=2),
            counterclock=False)
    tot = maj + mino
    ax2.text(0, 0.12, f"{100*maj/tot:.0f}%", ha="center", color=BLUE, fontsize=17, weight="bold")
    ax2.text(0, -0.05, "major", ha="center", color=INK2, fontsize=9)
    ax2.text(0, -0.30, f"{100*mino/tot:.0f}% minor", ha="center", color=ORANGE, fontsize=9)
    _title(fig, 0.09, 0.45, "major vs. minor", size=12)

    # top full keys
    ax3 = fig.add_axes([0.55, 0.13, 0.36, 0.30])
    top = fullkey.most_common(8)[::-1]
    yp = np.arange(len(top))
    ax3.barh(yp, [c for _, c in top], color=AQUA, edgecolor=SURFACE, height=0.6)
    ax3.set_yticks(yp); ax3.set_yticklabels([k for k, _ in top], fontsize=8.5, color=INK2)
    for yy, (_, c) in zip(yp, top):
        ax3.text(c, yy, f" {c:,}", va="center", color=INK, fontsize=8)
    _style(ax3, grid_axis="x"); ax3.set_xlabel("tracks")
    _title(fig, 0.55, 0.45, "top keys", size=12)
    _footer(fig, 3, total)
    pdf.savefig(fig); plt.close(fig)


def _loudness(plt, pdf, rows, lufs, dync, total):
    fig = plt.figure(figsize=(8.5, 11))
    _title(fig, 0.09, 0.93, "LOUDNESS & DYNAMICS", size=22)
    _title(fig, 0.09, 0.905, "integrated loudness (LUFS) and dynamic range", size=11,
           color=INK2, weight="normal")
    ax = fig.add_axes([0.09, 0.52, 0.82, 0.33])
    mean = float(np.mean(lufs)); med = float(np.median(lufs))
    _hist_ax(ax, lufs, bins=40, rng=(-35, -2), mean=mean, median=med)
    ax.set_xlabel("integrated loudness (LUFS)"); ax.set_ylabel("tracks")
    ax.text(mean + 0.4, ax.get_ylim()[1] * 0.9, f"mean {mean:.1f}", color=ORANGE, fontsize=8.5)
    _title(fig, 0.09, 0.875, "loudness distribution", size=12)

    ax2 = fig.add_axes([0.09, 0.13, 0.82, 0.30])
    mean2 = float(np.mean(dync)); med2 = float(np.median(dync))
    _hist_ax(ax2, dync, bins=40, rng=(0, float(np.percentile(dync, 99))),
             color=AQUA, mean=mean2, median=med2)
    ax2.set_xlabel("dynamic complexity  (higher = more dynamic range)")
    ax2.set_ylabel("tracks")
    _title(fig, 0.09, 0.45, "dynamic complexity", size=12)
    fig.text(0.09, 0.10, f"Median {med:.1f} LUFS — "
             + ("quite compressed/loud" if med > -12 else
                "healthy dynamic range" if med < -16 else "moderately loud")
             + f".   Median dynamic complexity {med2:.1f}.",
             color=MUTED, fontsize=9)
    _footer(fig, 4, total)
    pdf.savefig(fig); plt.close(fig)


def _energy(plt, pdf, rows, dance, centroid, total):
    fig = plt.figure(figsize=(8.5, 11))
    _title(fig, 0.09, 0.93, "ENERGY & TIMBRE", size=22)
    _title(fig, 0.09, 0.905, "danceability and brightness", size=11,
           color=INK2, weight="normal")
    ax = fig.add_axes([0.09, 0.52, 0.82, 0.33])
    _hist_ax(ax, dance, bins=40, rng=(0, float(np.percentile(dance, 99))),
             color=VIOLET, mean=float(np.mean(dance)), median=float(np.median(dance)))
    ax.set_xlabel("danceability  (higher = more danceable groove)")
    ax.set_ylabel("tracks")
    _title(fig, 0.09, 0.875, "danceability", size=12)

    ax2 = fig.add_axes([0.09, 0.13, 0.82, 0.30])
    _hist_ax(ax2, centroid, bins=40, rng=(0, float(np.percentile(centroid, 99))),
             color=YELLOW, mean=float(np.mean(centroid)), median=float(np.median(centroid)))
    ax2.set_xlabel("spectral centroid (Hz)  — brightness of the sound")
    ax2.set_ylabel("tracks")
    _title(fig, 0.09, 0.45, "brightness (spectral centroid)", size=12)
    _footer(fig, 5, total)
    pdf.savefig(fig); plt.close(fig)


def _topbar(fig, rect, pairs, color, xlabel, title):
    ax = fig.add_axes(rect)
    pairs = pairs[::-1]
    yp = np.arange(len(pairs))
    ax.barh(yp, [v for _, v in pairs], color=color, edgecolor=SURFACE, height=0.68)
    ax.set_yticks(yp)
    ax.set_yticklabels([k[:26] for k, _ in pairs], fontsize=8, color=INK2)
    mx = max(v for _, v in pairs)
    for yy, (_, v) in zip(yp, pairs):
        lab = f" {v:,.0f}" if v >= 10 else f" {v:.1f}"
        ax.text(v + mx * 0.01, yy, lab, va="center", color=INK, fontsize=7.5)
    _style(ax, grid_axis="x"); ax.set_xlabel(xlabel)
    _title(fig, rect[0], rect[1] + rect[3] + 0.015, title, size=12)
    return ax


def _artists(plt, pdf, rows, total):
    fig = plt.figure(figsize=(8.5, 11))
    _title(fig, 0.09, 0.93, "ARTISTS", size=22)
    _title(fig, 0.09, 0.905, "who dominates the shelves", size=11,
           color=INK2, weight="normal")
    from collections import Counter, defaultdict
    cnt = Counter(); hrs = defaultdict(float)
    for r in rows:
        a = r["tag_artist"]
        if not a:
            continue
        cnt[a] += 1
        hrs[a] += (r["duration"] or 0) / 3600.0
    _topbar(fig, [0.30, 0.52, 0.62, 0.34], cnt.most_common(15), BLUE,
            "tracks", "most tracks")
    top_hrs = sorted(hrs.items(), key=lambda kv: kv[1], reverse=True)[:15]
    _topbar(fig, [0.30, 0.10, 0.62, 0.34], top_hrs, ORANGE,
            "hours of audio", "most audio in the library (total runtime, hrs)")
    _footer(fig, 6, total)
    pdf.savefig(fig); plt.close(fig)


def _genres(plt, pdf, rows, total):
    fig = plt.figure(figsize=(8.5, 11))
    _title(fig, 0.09, 0.93, "GENRES", size=22)
    _title(fig, 0.09, 0.905, "the collection's palette, by tag", size=11,
           color=INK2, weight="normal")
    from collections import Counter
    cnt = Counter(r["tag_genre"] for r in rows if r["tag_genre"])
    _topbar(fig, [0.34, 0.14, 0.58, 0.72], cnt.most_common(16), AQUA,
            "tracks", "top genres")
    _footer(fig, 7, total)
    pdf.savefig(fig); plt.close(fig)


def _era(plt, pdf, rows, total):
    fig = plt.figure(figsize=(8.5, 11))
    _title(fig, 0.09, 0.93, "THROUGH THE YEARS", size=22)
    from collections import Counter, defaultdict
    dec_cnt = Counter(); dec_lufs = defaultdict(list)
    dated = 0
    for r in rows:
        y = _year(r["tag_date"])
        if not y or y < 1940 or y > 2026:
            continue
        dated += 1
        dec = (y // 10) * 10
        dec_cnt[dec] += 1
        if r["loudness_integrated"] is not None and -40 < r["loudness_integrated"] < 0:
            dec_lufs[dec].append(r["loudness_integrated"])
    decs = sorted(dec_cnt)
    _title(fig, 0.09, 0.905, f"based on {dated:,} tracks with a year tag", size=11,
           color=INK2, weight="normal")

    ax = fig.add_axes([0.09, 0.52, 0.82, 0.33])
    ax.bar([str(d) + "s" for d in decs], [dec_cnt[d] for d in decs],
           color=BLUE, edgecolor=SURFACE, width=0.72)
    _style(ax); ax.set_ylabel("tracks"); ax.tick_params(axis="x", labelsize=8)
    _title(fig, 0.09, 0.875, "tracks by decade", size=12)

    # loudness war: median LUFS per decade
    ax2 = fig.add_axes([0.09, 0.13, 0.82, 0.30])
    med = [float(np.median(dec_lufs[d])) if dec_lufs[d] else np.nan for d in decs]
    ax2.plot([str(d) + "s" for d in decs], med, color=ORANGE, lw=2, marker="o", ms=6)
    _style(ax2); ax2.set_ylabel("median LUFS")
    ax2.tick_params(axis="x", labelsize=8)
    _title(fig, 0.09, 0.45, "the loudness war — median loudness by decade", size=12)
    fig.text(0.09, 0.10, "Rising loudness toward recent decades is the mastering "
             "'loudness war' in your own collection.", color=MUTED, fontsize=9)
    _footer(fig, 8, total)
    pdf.savefig(fig); plt.close(fig)


def _superlatives(plt, pdf, con, total):
    fig = plt.figure(figsize=(8.5, 11))
    _title(fig, 0.09, 0.93, "RECORD HOLDERS", size=22)
    _title(fig, 0.09, 0.905, "the extremes of the collection", size=11,
           color=INK2, weight="normal")

    def one(order, where="1=1", fmt=lambda r: ""):
        r = con.execute(
            f"SELECT tag_artist,tag_title,rel_path,bpm,duration,loudness_integrated,"
            f"danceability,dissonance,spectral_centroid FROM tracks "
            f"WHERE status='ok' AND {where} ORDER BY {order} LIMIT 1").fetchone()
        return r

    items = [
        ("FASTEST", "bpm DESC", "duration>60 AND bpm<250", lambda r: f"{r['bpm']:.0f} BPM", ORANGE),
        ("SLOWEST", "bpm ASC", "duration>60 AND bpm>20", lambda r: f"{r['bpm']:.0f} BPM", BLUE),
        ("LOUDEST", "loudness_integrated DESC", "loudness_integrated<0", lambda r: f"{r['loudness_integrated']:.1f} LUFS", RED),
        ("QUIETEST", "loudness_integrated ASC", "loudness_integrated>-40", lambda r: f"{r['loudness_integrated']:.1f} LUFS", AQUA),
        ("LONGEST", "duration DESC", "1=1", lambda r: f"{r['duration']/60:.0f} min", VIOLET),
        ("SHORTEST", "duration ASC", "duration>5", lambda r: f"{r['duration']:.0f} sec", YELLOW),
        ("MOST DANCEABLE", "danceability DESC", "duration>60", lambda r: f"dance {r['danceability']:.2f}", MAGENTA),
        ("MOST DISSONANT", "dissonance DESC", "duration>60", lambda r: f"dissonance {r['dissonance']:.2f}", ORANGE),
        ("BRIGHTEST", "spectral_centroid DESC", "duration>60", lambda r: f"{r['spectral_centroid']:.0f} Hz", YELLOW),
        ("DARKEST", "spectral_centroid ASC", "duration>60 AND spectral_centroid>0", lambda r: f"{r['spectral_centroid']:.0f} Hz", BLUE),
    ]
    y = 0.85
    for i, (label, order, where, fmt, color) in enumerate(items):
        r = one(order, where, fmt)
        if not r:
            continue
        yy = 0.855 - i * 0.078
        fig.text(0.09, yy, label, color=color, fontsize=11, weight="bold")
        fig.text(0.09, yy - 0.028, fmt(r), color=INK2, fontsize=9)
        title = (r["tag_title"] or (r["rel_path"] or "").split("/")[-1])[:44]
        artist = (r["tag_artist"] or "unknown")[:34]
        fig.text(0.42, yy, title, color=INK, fontsize=10.5, weight="bold")
        fig.text(0.42, yy - 0.028, artist, color=MUTED, fontsize=9)
    _footer(fig, 9, total)
    pdf.savefig(fig); plt.close(fig)
