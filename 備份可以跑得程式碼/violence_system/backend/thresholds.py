# backend/thresholds.py
import json
from pathlib import Path
from backend.config import DEFAULT_THRESHOLDS

def load_thresholds(output_dir: str):
    p = Path(output_dir) / "thresholds.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return DEFAULT_THRESHOLDS
