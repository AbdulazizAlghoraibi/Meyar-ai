import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep tests lightweight and local by default.
os.environ.setdefault("MEYAR_SKIP_ENGINE_INIT", "true")
os.environ.setdefault("MEYAR_AUTH_ENABLED", "false")
