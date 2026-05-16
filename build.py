"""Build a single-file Windows .exe with smollm2-360m bundled.

Usage:
    pip install pyinstaller
    python build.py

Output: dist/calgacus.exe (~280 MB).
The bundled smollm2-360m runs fully offline. Selecting any other catalog
model via the CLI triggers an unauthenticated HuggingFace download (no
HF_TOKEN is bundled -- the .env file is NOT shipped on purpose). That
works fine but is slower / rate-limited compared to running from source
with .env in place.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "build" / "stage"
DIST = ROOT / "dist"

# The single bundled model. Keep in sync with MODEL_CATALOG in calgacus.py.
ALIAS = "smollm2-360m"
REPO = "bartowski/SmolLM2-360M-Instruct-GGUF"
FILENAME = "SmolLM2-360M-Instruct-Q4_K_M.gguf"


def main() -> int:
    print(f"[build] locating {ALIAS} (uses HF cache if already downloaded)")
    model_path = Path(hf_hub_download(repo_id=REPO, filename=FILENAME))
    size_mb = model_path.stat().st_size / 1024 / 1024
    print(f"        {model_path}  ({size_mb:.0f} MB)")

    # Stage the model under models/<alias>.gguf so the runtime resolver finds it.
    staged = STAGE / "models" / f"{ALIAS}.gguf"
    staged.parent.mkdir(parents=True, exist_ok=True)
    if staged.exists():
        staged.unlink()
    shutil.copy2(model_path, staged)
    print(f"        staged at {staged}")

    sep = ";" if sys.platform == "win32" else ":"
    add_data = f"{staged}{sep}models"

    # huggingface_hub has optional torch/tf/jax code paths that PyInstaller
    # would otherwise pull in. Without these excludes the exe balloons to
    # 3 GB+ from torch (~1 GB) and onnxruntime+TensorRT providers (~500 MB).
    # We don't import any of these; the excludes keep the exe lean.
    excludes = [
        # ML framework giants -- huggingface_hub touches optional code paths
        "torch", "torchvision", "torchaudio",
        "tensorflow", "tensorboard", "tensorrt",
        "jax", "jaxlib", "flax",
        "onnx", "onnxruntime",
        # HF ecosystem we don't use
        "transformers", "accelerate", "safetensors",
        "datasets", "tokenizers", "sentencepiece",
        # Notebook / sci stack
        "IPython", "jupyter", "notebook",
        "matplotlib", "scipy", "pandas", "sympy",
        # Imaging / GUI libs we don't use (we use stdlib tkinter)
        "PIL", "Pillow", "cv2",
        "PyQt5", "PyQt6", "PySide2", "PySide6", "wx",
        # Geo / ML deps that occasionally get hooked
        "pyproj", "fiona", "geopandas", "shapely", "bitsandbytes",
    ]

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile",
        "--name", "calgacus",
        "--add-data", add_data,
        # llama-cpp-python ships native binaries (libllama.dll on Windows).
        # --collect-all grabs Python modules + data files + binaries.
        "--collect-all", "llama_cpp",
        "--noconfirm",
    ]
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "calgacus.py"))
    print(f"[build] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    exe = DIST / ("calgacus.exe" if sys.platform == "win32" else "calgacus")
    if exe.is_file():
        print(f"\n[build] OK -> {exe}  ({exe.stat().st_size / 1024 / 1024:.0f} MB)")
        return 0
    print(f"\n[build] FAILED: expected {exe} not found", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
