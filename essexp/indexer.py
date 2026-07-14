"""Parallel, resumable, segfault-tolerant indexing of the collection.

Essentia is a C++ library and will occasionally *hard crash* (SIGSEGV via the
bundled FFmpeg) on a malformed file — something Python cannot catch. So instead
of a ProcessPoolExecutor (where one dead worker poisons the whole pool), we run
persistent workers with explicit per-file assignment:

  - the parent assigns exactly one file to each worker and remembers it;
  - workers send results back on a shared queue;
  - if a worker process dies (negative exitcode = killed by signal), the parent
    knows precisely which file killed it, records that one file as a crash
    error, respawns a fresh worker, and keeps going.

The parent is the sole SQLite writer and commits after every file, so the whole
collection finishes in a single pass regardless of poison files, and an
interrupted run still resumes cleanly.
"""
import json
import multiprocessing as mp
import os
import signal
import time

from . import config, db
from .extract import analyze

# Recycle a worker after this many files to bound any C-level memory growth.
RECYCLE_AFTER = 250

# Cache the (slow, over-SMB) directory walk so resumes don't re-walk every time.
SCAN_CACHE = config.DATA_DIR / "scan_cache.json"
SCAN_CACHE_TTL = 6 * 3600  # seconds


def scan(root=None, use_cache=True) -> list:
    """Walk the collection. Returns [(path, rel_path, size, mtime), ...].

    The walk hits the SMB share and can take minutes, so results are cached to
    disk and reused for SCAN_CACHE_TTL. Pass use_cache=False (CLI --rescan) to
    force a fresh walk and pick up newly added/removed files.
    """
    root = str(root or config.MUSIC_ROOT)
    if use_cache and SCAN_CACHE.exists():
        try:
            blob = json.loads(SCAN_CACHE.read_text())
            age = time.time() - blob.get("scanned_at", 0)
            if blob.get("root") == root and age < SCAN_CACHE_TTL:
                print(f"  using cached file list ({len(blob['files'])} files, "
                      f"{int(age/60)}m old; --rescan to refresh)", flush=True)
                return [tuple(x) for x in blob["files"]]
        except Exception:
            pass

    found = []
    dirs = files = 0
    t0 = time.time()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(("#recycle", "@eaDir", "."))]
        dirs += 1
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in config.AUDIO_EXTS:
                continue
            full = os.path.join(dirpath, fn)
            try:
                st = os.stat(full)
            except OSError:
                continue
            found.append((full, os.path.relpath(full, root), st.st_size, st.st_mtime))
            files += 1
        if dirs % 100 == 0:
            print(f"  scanning... {dirs} dirs, {files} audio files "
                  f"({time.time() - t0:.0f}s)", flush=True)
    try:
        SCAN_CACHE.write_text(json.dumps(
            {"root": root, "scanned_at": time.time(), "files": found}))
    except Exception:
        pass
    return found


def compute_pending(files, indexed, retry_errors=False) -> list:
    """Filter scanned files down to those needing (re)analysis."""
    pending = []
    for fi in files:
        path, _rel, size, mtime = fi
        rec = indexed.get(path)
        if rec is None:
            pending.append(fi)
            continue
        old_size, old_mtime, status = rec
        changed = (old_size != size) or (abs((old_mtime or 0) - mtime) > 1)
        if status == "ok" and not changed:
            continue
        if status == "error" and not retry_errors and not changed:
            continue
        pending.append(fi)
    return pending


class _AlarmTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _AlarmTimeout()


def _worker_loop(task_q, result_q, timeout):
    """Persistent worker: pull a fileinfo, analyze, return result. Blocks for work."""
    while True:
        fi = task_q.get()
        if fi is None:  # sentinel: shut down
            return
        path = fi[0]
        t0 = time.time()
        try:
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(timeout)
        except (ValueError, OSError):
            pass
        try:
            flat = analyze(path)
            result_q.put((fi, flat, None, time.time() - t0))
        except _AlarmTimeout:
            result_q.put((fi, None, f"timeout after {timeout}s", time.time() - t0))
        except Exception as e:  # noqa: BLE001
            result_q.put((fi, None, f"{type(e).__name__}: {e}", time.time() - t0))
        finally:
            try:
                signal.alarm(0)
            except (ValueError, OSError):
                pass


def _fmt_eta(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def run(limit=None, workers=None, retry_errors=False, root=None, rescan=False):
    workers = workers or config.DEFAULT_WORKERS
    con = db.connect()
    db.init_schema(con)

    print(f"Scanning {root or config.MUSIC_ROOT} ...", flush=True)
    files = scan(root, use_cache=not rescan)
    indexed = db.indexed_paths(con)
    pending = compute_pending(files, indexed, retry_errors=retry_errors)
    done_already = len(files) - len(pending)
    if limit:
        pending = pending[:limit]

    print(f"  {len(files)} audio files found | {done_already} already indexed "
          f"| {len(pending)} to process | {workers} workers", flush=True)
    if not pending:
        print("Nothing to do.")
        con.close()
        return {"processed": 0, "ok": 0, "error": 0}

    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    timeout = config.ANALYSIS_TIMEOUT

    class Slot:
        __slots__ = ("proc", "task_q", "current", "count")

    def spawn():
        s = Slot()
        s.task_q = ctx.Queue()
        s.proc = ctx.Process(target=_worker_loop, args=(s.task_q, result_q, timeout),
                             daemon=True)
        s.proc.start()
        s.current = None
        s.count = 0
        return s

    slots = [spawn() for _ in range(workers)]
    queue = list(pending)
    qi = 0
    ok = err = crashed = processed = 0
    total = len(pending)
    start = time.time()

    def assign(slot):
        nonlocal qi
        if qi < len(queue):
            fi = queue[qi]; qi += 1
            slot.current = fi
            slot.task_q.put(fi)
            return True
        return False

    def record(fi, flat, error, secs):
        nonlocal ok, err, processed
        path, rel, size, mtime = fi
        processed += 1
        if error is None:
            db.upsert_ok(con, path=path, rel_path=rel, file_size=size,
                         file_mtime=mtime, analysis_seconds=secs, flat=flat)
            ok += 1
        else:
            db.upsert_error(con, path=path, rel_path=rel, file_size=size,
                            file_mtime=mtime, error=error)
            err += 1

    def progress():
        elapsed = time.time() - start
        rate = processed / elapsed if elapsed else 0
        eta = _fmt_eta((total - processed) / rate) if rate else "?"
        print(f"  [{processed}/{total}] ok={ok} err={err} crash={crashed} "
              f"| {rate:.2f} files/s | ETA {eta}", flush=True)

    try:
        for s in slots:
            assign(s)
        while any(s.current is not None for s in slots):
            # 1) drain any finished results
            drained = False
            while True:
                try:
                    fi, flat, error, secs = result_q.get(timeout=0.5)
                except Exception:
                    break
                drained = True
                # find the slot that owned this file and free it
                owner = next((s for s in slots if s.current and s.current[0] == fi[0]), None)
                record(fi, flat, error, secs)
                if owner is not None:
                    owner.count += 1
                    owner.current = None
                    if owner.count >= RECYCLE_AFTER and owner.proc.is_alive():
                        owner.task_q.put(None)      # graceful stop
                        owner.proc.join(timeout=5)
                        idx = slots.index(owner)
                        slots[idx] = owner = spawn()
                    assign(owner)
                if processed % 20 == 0:
                    progress()
            # 2) detect crashed workers (died with a file in flight)
            for i, s in enumerate(slots):
                if s.current is not None and not s.proc.is_alive():
                    fi = s.current
                    record(fi, None,
                           f"essentia segfault (worker killed, signal {s.proc.exitcode})", None)
                    crashed += 1
                    print(f"  ! segfault on {fi[1]} — skipped, worker respawned", flush=True)
                    slots[i] = new = spawn()
                    assign(new)
            if not drained:
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nInterrupted — progress saved, re-run to resume.", flush=True)
        for s in slots:
            try:
                s.proc.terminate()
            except Exception:
                pass
        con.close()
        return {"processed": processed, "ok": ok, "error": err, "crashed": crashed,
                "interrupted": True}

    for s in slots:
        try:
            s.task_q.put(None)
            s.proc.join(timeout=3)
        except Exception:
            pass
    elapsed = time.time() - start
    progress()
    print(f"Done: {ok} ok, {err} error, {crashed} segfault-skipped in "
          f"{_fmt_eta(elapsed)} ({processed / elapsed:.2f} files/s).", flush=True)
    con.close()
    return {"processed": processed, "ok": ok, "error": err, "crashed": crashed}
