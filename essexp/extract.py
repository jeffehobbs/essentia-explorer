"""Essentia MusicExtractor wrapper.

Runs the full MusicExtractor on a file and returns a flat {descriptor: value}
dict covering everything Essentia derives. numpy arrays become plain lists so
the result is JSON-serializable and picklable across process boundaries.
"""
import os
import sys


def _flatten_pool(pool) -> dict:
    import numpy as np
    out = {}
    for k in pool.descriptorNames():
        v = pool[k]
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (list, tuple)):
            out[k] = [x.tolist() if hasattr(x, "tolist") else x for x in v]
        elif hasattr(v, "tolist"):  # numpy scalar
            out[k] = v.tolist()
        else:
            out[k] = v
    return out


def analyze(path: str) -> dict:
    """Analyze one audio file. Returns the flat descriptor dict.

    Raises on failure (caller records the error). stderr from the C++ layer is
    suppressed to keep batch logs readable.
    """
    import essentia
    import essentia.standard as es

    essentia.log.warningActive = False
    essentia.log.infoActive = False

    # Redirect the noisy C-level stderr for the duration of the analysis.
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(2)
    try:
        os.dup2(devnull, 2)
        features, _frames = es.MusicExtractor()(path)
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)

    return _flatten_pool(features)


if __name__ == "__main__":
    # Manual smoke test: python -m essexp.extract <file>
    import json
    flat = analyze(sys.argv[1])
    print(f"{len(flat)} descriptors")
    for k in ("rhythm.bpm", "tonal.key_edma.key", "tonal.key_edma.scale",
              "lowlevel.loudness_ebu128.integrated", "rhythm.danceability"):
        print(f"  {k} = {flat.get(k)}")
    if "--json" in sys.argv:
        print(json.dumps(flat, indent=2)[:2000])
