import sys
from pathlib import Path

# Automatically add repo root to sys.path during test discovery
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
