"""Download oddadmix/tiny-voca-english into ./tiny-voca-english/.

Only the files the server needs: onnx/, phonemizer/, code/dizione/ and
config.json. The PyTorch checkpoints (~23 MB) and sample wavs are skipped.
Run from the project root with the venv python.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

MODEL_REPO = os.environ.get("MODEL_REPO", "oddadmix/tiny-voca-english").strip() or "oddadmix/tiny-voca-english"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "tiny-voca-english"))
if not MODEL_DIR.is_absolute():
    MODEL_DIR = ROOT / MODEL_DIR


def main() -> None:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        MODEL_REPO,
        local_dir=str(MODEL_DIR),
        allow_patterns=["onnx/*", "phonemizer/*", "code/dizione/*", "config.json", "LICENSE"],
        token=os.environ.get("HF_TOKEN") or None,
    )
    total = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    print(f"downloaded {MODEL_REPO} -> {path} ({total / 1e6:.1f} MB, {len([p for p in Path(path).rglob('*') if p.is_file()])} files)")


if __name__ == "__main__":
    main()
