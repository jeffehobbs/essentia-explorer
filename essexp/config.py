"""Project configuration and paths."""
import os
from pathlib import Path

# Root of the music collection (SMB share mounted on macOS).
MUSIC_ROOT = Path(os.environ.get("ESSEXP_MUSIC_ROOT", "/Volumes/music"))

# Where the app keeps its own state.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ESSEXP_DATA_DIR", PROJECT_DIR / "data"))
DB_PATH = Path(os.environ.get("ESSEXP_DB", DATA_DIR / "essentia.db"))

# Audio extensions we attempt to analyze.
AUDIO_EXTS = {".mp3", ".m4a", ".flac", ".aac", ".ogg", ".oga",
              ".wav", ".aiff", ".aif", ".wma", ".opus"}

# Default worker count for parallel analysis.
DEFAULT_WORKERS = int(os.environ.get("ESSEXP_WORKERS", max(2, (os.cpu_count() or 4) - 4)))

# Per-file analysis timeout (seconds). Essentia can occasionally hang on odd files.
ANALYSIS_TIMEOUT = int(os.environ.get("ESSEXP_TIMEOUT", "180"))

DATA_DIR.mkdir(parents=True, exist_ok=True)
