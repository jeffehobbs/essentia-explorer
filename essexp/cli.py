"""Command-line entrypoint: index the collection and explore the results.

    python -m essexp index [--limit N] [--workers N] [--retry-errors] [--root PATH]
    python -m essexp stats
    python -m essexp show <track_id | path-substring>
    python -m essexp search [--artist X] [--key X] [--min-bpm N] [--max-bpm N] [--sql "..."]
    python -m essexp catalog        # list every descriptor Essentia produced
"""
import argparse
import sys

from . import config, db, indexer


def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def cmd_index(args):
    indexer.run(limit=args.limit, workers=args.workers,
                retry_errors=args.retry_errors, root=args.root, rescan=args.rescan)


def cmd_stats(args):
    con = db.connect()
    db.init_schema(con)
    total = con.execute("SELECT COUNT(*) c FROM tracks").fetchone()["c"]
    ok = con.execute("SELECT COUNT(*) c FROM tracks WHERE status='ok'").fetchone()["c"]
    errs = con.execute("SELECT COUNT(*) c FROM tracks WHERE status='error'").fetchone()["c"]
    print(f"Database: {config.DB_PATH}")
    print(f"Tracks recorded : {total}")
    print(f"  analyzed ok   : {ok}")
    print(f"  errored       : {errs}")
    if ok:
        row = con.execute(
            "SELECT AVG(bpm) bpm, MIN(bpm) mn, MAX(bpm) mx, AVG(duration) dur, "
            "AVG(loudness_integrated) loud, SUM(duration)/3600.0 hours, "
            "COUNT(DISTINCT tag_artist) artists FROM tracks WHERE status='ok'"
        ).fetchone()
        print(f"\nCollection summary ({ok} analyzed tracks):")
        print(f"  distinct artists (by tag): {row['artists']}")
        print(f"  total audio            : {_fmt(row['hours'],1)} hours")
        print(f"  mean track length      : {_fmt(row['dur'],1)} s")
        print(f"  BPM  mean/min/max      : {_fmt(row['bpm'])} / {_fmt(row['mn'])} / {_fmt(row['mx'])}")
        print(f"  mean integrated loudness: {_fmt(row['loud'],1)} LUFS")
        print("\n  Top keys (edma):")
        for r in con.execute(
            "SELECT key_edma||' '||key_edma_scale k, COUNT(*) c FROM tracks "
            "WHERE status='ok' GROUP BY k ORDER BY c DESC LIMIT 8"):
            print(f"    {r['k']:<10} {r['c']}")
        print("\n  Codecs:")
        for r in con.execute(
            "SELECT codec, COUNT(*) c FROM tracks WHERE status='ok' "
            "GROUP BY codec ORDER BY c DESC"):
            print(f"    {r['codec']:<8} {r['c']}")
    if errs:
        print("\n  Sample errors:")
        for r in con.execute(
            "SELECT rel_path, error FROM tracks WHERE status='error' LIMIT 5"):
            print(f"    {r['rel_path']}: {r['error']}")
    con.close()


def cmd_show(args):
    con = db.connect()
    key = args.target
    if key.isdigit():
        row = con.execute("SELECT * FROM tracks WHERE id=?", (int(key),)).fetchone()
    else:
        row = con.execute("SELECT * FROM tracks WHERE path LIKE ? OR rel_path LIKE ? LIMIT 1",
                          (f"%{key}%", f"%{key}%")).fetchone()
    if not row:
        print("No match.")
        con.close()
        return
    print(f"[{row['id']}] {row['rel_path']}")
    print(f"  status={row['status']}  analyzed={row['indexed_at']}  in {_fmt(row['analysis_seconds'])}s")
    if row["status"] != "ok":
        print(f"  error: {row['error']}")
        con.close()
        return
    print(f"  {row['tag_artist']} — {row['tag_title']} ({row['tag_album']}, {row['tag_date']})")
    print(f"  {row['codec']} {_fmt(row['bit_rate']/1000,0)}kbps  {_fmt(row['duration'],1)}s  "
          f"genre={row['tag_genre']}")
    print(f"  BPM {_fmt(row['bpm'])} (peaks {_fmt(row['bpm_first_peak'],0)}/{_fmt(row['bpm_second_peak'],0)})"
          f"  danceability {_fmt(row['danceability'])}  onset_rate {_fmt(row['onset_rate'])}")
    print(f"  key: edma={row['key_edma']} {row['key_edma_scale']} ({_fmt(row['key_edma_strength'])}) "
          f"krumhansl={row['key_krumhansl']} {row['key_krumhansl_scale']} "
          f"temperley={row['key_temperley']} {row['key_temperley_scale']}")
    print(f"  chords: {row['chords_key']} {row['chords_scale']}  tuning {_fmt(row['tuning_frequency'],1)}Hz")
    print(f"  loudness: integrated {_fmt(row['loudness_integrated'],1)} LUFS  range {_fmt(row['loudness_range'],1)}  "
          f"dyn_complexity {_fmt(row['dynamic_complexity'])}")
    print(f"  timbre: centroid {_fmt(row['spectral_centroid'],0)}Hz  dissonance {_fmt(row['dissonance'])}  "
          f"zcr {_fmt(row['zerocrossingrate'],4)}  pitch_salience {_fmt(row['pitch_salience'])}")
    if args.full:
        feats = db.load_features(con, row["id"])
        print(f"\n  --- full pool: {len(feats)} descriptors ---")
        for k in sorted(feats):
            v = feats[k]
            if isinstance(v, list):
                v = f"[array len={len(v)}]"
            print(f"    {k} = {v}")
    con.close()


def cmd_search(args):
    con = db.connect()
    where, params = ["status='ok'"], []
    if args.artist:
        where.append("tag_artist LIKE ?"); params.append(f"%{args.artist}%")
    if args.key:
        where.append("key_edma=?"); params.append(args.key)
    if args.min_bpm is not None:
        where.append("bpm>=?"); params.append(args.min_bpm)
    if args.max_bpm is not None:
        where.append("bpm<=?"); params.append(args.max_bpm)
    if args.sql:
        where.append(f"({args.sql})")
    q = ("SELECT id, tag_artist, tag_title, bpm, key_edma, key_edma_scale, "
         "loudness_integrated, danceability FROM tracks WHERE " + " AND ".join(where) +
         " ORDER BY tag_artist, tag_title LIMIT ?")
    params.append(args.limit)
    rows = con.execute(q, params).fetchall()
    print(f"{'id':>6}  {'artist':<22} {'title':<30} {'bpm':>6} {'key':>7} {'LUFS':>6} {'dance':>5}")
    for r in rows:
        print(f"{r['id']:>6}  {(r['tag_artist'] or '')[:22]:<22} {(r['tag_title'] or '')[:30]:<30} "
              f"{_fmt(r['bpm'],1):>6} {(r['key_edma'] or '')+' '+(r['key_edma_scale'] or '')[:3]:>7} "
              f"{_fmt(r['loudness_integrated'],1):>6} {_fmt(r['danceability']):>5}")
    print(f"\n{len(rows)} rows.")
    con.close()


def cmd_loops(args):
    from . import loops
    if args.loops_cmd == "extract":
        loops.extract(limit=args.limit, bars=args.bars, top=args.top,
                      artist=args.artist, min_loopability=args.min_loopability,
                      xfade_ms=args.xfade, stem=args.stem, sep=args.sep,
                      demucs_model=args.demucs_model)
    elif args.loops_cmd == "list":
        con = db.connect()
        db.init_loops_schema(con)
        where, params = ["1=1"], []
        if args.type:
            where.append("loop_type=?"); params.append(args.type)
        if getattr(args, "stem", None):
            where.append("stem=?"); params.append(args.stem)
        if args.camelot:
            where.append("camelot=?"); params.append(args.camelot)
        if args.min_bpm is not None:
            where.append("bpm>=?"); params.append(args.min_bpm)
        if args.max_bpm is not None:
            where.append("bpm<=?"); params.append(args.max_bpm)
        rows = con.execute(
            "SELECT * FROM loops WHERE " + " AND ".join(where) +
            " ORDER BY loopability DESC LIMIT ?", params + [args.limit]).fetchall()
        print(f"{'id':>4} {'type':<8}{'bars':>4}{'bpm':>6} {'key':>7}{'cam':>4} "
              f"{'loop':>5}{'seam':>5}{'homo':>5}  source")
        for r in rows:
            print(f"{r['id']:>4} {(r['loop_type'] or ''):<8}{r['bars']:>4}"
                  f"{_fmt(r['bpm'],0):>6} {(r['key'] or '')+' '+(r['key_scale'] or '')[:3]:>7}"
                  f"{(r['camelot'] or ''):>4} {_fmt(r['loopability']):>5}"
                  f"{_fmt(r['seam']):>5}{_fmt(r['homogeneity']):>5}  "
                  f"{(r['rel_path'] or '')[:38]}")
        print(f"\n{len(rows)} loops. Audio in: {__import__('essexp.loops', fromlist=['LOOPS_DIR']).LOOPS_DIR}")
        con.close()


def cmd_profile(args):
    from . import profile
    out = profile.build(args.out)
    print(f"Wrote {out}")


def cmd_catalog(args):
    """Dump the full descriptor catalog from one analyzed track."""
    con = db.connect()
    row = con.execute("SELECT id FROM tracks WHERE status='ok' LIMIT 1").fetchone()
    if not row:
        print("No analyzed tracks yet. Run `index` first.")
        con.close()
        return
    feats = db.load_features(con, row["id"])
    groups = {}
    for k in sorted(feats):
        top = k.split(".")[0]
        v = feats[k]
        kind = "array" if isinstance(v, list) else type(v).__name__
        groups.setdefault(top, []).append((k, kind))
    print(f"Essentia descriptor catalog ({len(feats)} total):\n")
    for top in sorted(groups):
        print(f"[{top}] {len(groups[top])} descriptors")
        for k, kind in groups[top]:
            print(f"  {k}  ({kind})")
    con.close()


def main(argv=None):
    p = argparse.ArgumentParser(prog="essexp", description="Essentia music explorer")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="analyze the collection")
    pi.add_argument("--limit", type=int, default=None)
    pi.add_argument("--workers", type=int, default=None)
    pi.add_argument("--retry-errors", action="store_true")
    pi.add_argument("--rescan", action="store_true",
                    help="force a fresh SMB walk instead of the cached file list")
    pi.add_argument("--root", default=None)
    pi.set_defaults(func=cmd_index)

    ps = sub.add_parser("stats", help="collection summary")
    ps.set_defaults(func=cmd_stats)

    psh = sub.add_parser("show", help="show one track's features")
    psh.add_argument("target", help="track id or path substring")
    psh.add_argument("--full", action="store_true", help="dump the full descriptor pool")
    psh.set_defaults(func=cmd_show)

    pse = sub.add_parser("search", help="query analyzed tracks")
    pse.add_argument("--artist")
    pse.add_argument("--key")
    pse.add_argument("--min-bpm", type=float)
    pse.add_argument("--max-bpm", type=float)
    pse.add_argument("--sql", help="raw SQL predicate on the tracks table")
    pse.add_argument("--limit", type=int, default=50)
    pse.set_defaults(func=cmd_search)

    pc = sub.add_parser("catalog", help="list every descriptor Essentia produced")
    pc.set_defaults(func=cmd_catalog)

    pp = sub.add_parser("profile", help="build a shareable full-library PDF profile")
    pp.add_argument("--out", default=None, help="output PDF path")
    pp.set_defaults(func=cmd_profile)

    pl = sub.add_parser("loops", help="extract / browse a loop library")
    lsub = pl.add_subparsers(dest="loops_cmd", required=True)
    ple = lsub.add_parser("extract", help="carve loops from indexed tracks")
    ple.add_argument("--limit", type=int, default=8, help="tracks to process")
    ple.add_argument("--bars", type=float, default=1.0,
                     help="loop length in bars; fractional ok (0.5=half bar, 0.25=1 beat)")
    ple.add_argument("--top", type=int, default=2, help="loops per track")
    ple.add_argument("--artist")
    ple.add_argument("--min-loopability", type=float, default=0.0)
    ple.add_argument("--xfade", type=float, default=25.0,
                     help="seamless-wrap crossfade in ms (0 = hard cut)")
    ple.add_argument("--stem",
                     choices=["full", "drums", "bass", "vocals", "other",
                              "guitar", "piano", "harmonic"],
                     default="full", help="isolate a source (default full mix); "
                          "guitar/piano require the 6-source Demucs model")
    ple.add_argument("--sep", choices=["auto", "demucs", "hpss"], default="auto",
                     help="separation engine: demucs (neural, clean, slow) / hpss "
                          "(fast, whooshy) / auto (demucs for instrument stems, "
                          "hpss for harmonic)")
    ple.add_argument("--demucs-model",
                     choices=["auto", "htdemucs", "htdemucs_ft", "htdemucs_6s"],
                     default="auto", help="Demucs model; auto uses htdemucs_6s for "
                          "guitar/piano, htdemucs otherwise")
    pll = lsub.add_parser("list", help="browse extracted loops")
    pll.add_argument("--type")
    pll.add_argument("--stem",
                     choices=["full", "drums", "bass", "vocals", "other",
                              "guitar", "piano", "harmonic"])
    pll.add_argument("--camelot")
    pll.add_argument("--min-bpm", type=float)
    pll.add_argument("--max-bpm", type=float)
    pll.add_argument("--limit", type=int, default=50)
    pl.set_defaults(func=cmd_loops)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
