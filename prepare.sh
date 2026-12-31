#!/usr/bin/env bash
set -euo pipefail

LEEPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${LEEPS_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Python executable not found: ${PYTHON_BIN}" >&2
    exit 1
fi

if ! "${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 10) else 1)'; then
    echo "LEEPS requires Python 3.10; found $("${PYTHON_BIN}" --version 2>&1)." >&2
    exit 1
fi

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    echo "LEEPS requires Linux x86_64 with NVIDIA CUDA." >&2
    exit 1
fi

echo "Installing the pinned LEEPS Python environment..."
"${PYTHON_BIN}" -m pip install -r requirements.txt

# FlashAttention is intentionally not listed in requirements.txt. Its wheel is
# compiled for a specific Python/PyTorch/CUDA/C++ ABI combination. Provide a
# compatible local wheel through FLASH_ATTN_WHEEL when it is not preinstalled:
#
#   FLASH_ATTN_WHEEL=/path/to/flash_attn-2.8.3+cu12torch2.8...whl bash prepare.sh
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-}"

if [[ -n "${FLASH_ATTN_WHEEL}" && ! -f "${FLASH_ATTN_WHEEL}" ]]; then
    echo "FlashAttention wheel not found: ${FLASH_ATTN_WHEEL}" >&2
    exit 1
fi

if [[ -n "${FLASH_ATTN_WHEEL}" ]]; then
    echo "Installing FlashAttention wheel: ${FLASH_ATTN_WHEEL}"
    "${PYTHON_BIN}" -m pip install --no-deps "${FLASH_ATTN_WHEEL}"
elif "${PYTHON_BIN}" -c 'import flash_attn; assert flash_attn.__version__ == "2.8.3"' >/dev/null 2>&1; then
    echo "FlashAttention 2.8.3 is already installed."
else
    cat >&2 <<EOF
FlashAttention 2.8.3 is required but no compatible wheel was found.

Set FLASH_ATTN_WHEEL to the Linux/Python 3.10/PyTorch 2.8 wheel, then rerun:

  FLASH_ATTN_WHEEL=/path/to/flash_attn-2.8.3+cu12torch2.8cxx11abiFALSE-cp310-cp310-linux_x86_64.whl bash prepare.sh
EOF
    exit 1
fi

echo "Installing LEEPS in editable mode..."
"${PYTHON_BIN}" -m pip install --no-deps -e .

echo "Checking installed dependency metadata..."
"${PYTHON_BIN}" -m pip check

echo "Running a minimal import smoke test..."
"${PYTHON_BIN}" - <<'PY'
import importlib
from importlib.metadata import version

modules = [
    "accelerate",
    "antlr4",
    "datasets",
    "flash_attn",
    "hydra",
    "math_verify",
    "ray",
    "recipe.leeps.main_our",
    "tensordict",
    "torch",
    "torchaudio",
    "torchdata",
    "torchvision",
    "transformers",
    "verl",
    "vllm",
]

for module in modules:
    importlib.import_module(module)

expected_versions = {
    "antlr4-python3-runtime": "4.9.3",
    "datasets": "3.1.0",
    "math-verify": "0.9.0",
    "numpy": "1.26.4",
    "pyarrow": "20.0.0",
    "ray": "2.48.0",
    "tensordict": "0.8.0",
    "torch": "2.8.0",
    "torchaudio": "2.8.0",
    "torchdata": "0.11.0",
    "torchvision": "0.23.0",
    "transformers": "4.55.2",
    "vllm": "0.11.0",
}

for distribution, expected in expected_versions.items():
    actual = version(distribution)
    if actual != expected:
        raise RuntimeError(f"{distribution}: expected {expected}, found {actual}")

import torch

print(f"LEEPS environment is ready (torch={torch.__version__}, cuda={torch.version.cuda}).")
print(f"packaging={version('packaging')} (server freeze did not expose an exact portable version).")
if not torch.cuda.is_available():
    print("Warning: CUDA is not currently visible to PyTorch.")
PY
