import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# The app's memory (recent projects, text size) and its sample: never the user's own.
_own = tempfile.mkdtemp(prefix="polytrack-tests-")
os.environ["POLYTRACK_APP_DATA"] = _own
os.environ["POLYTRACK_SAMPLE"] = str(Path(_own) / "sample")
