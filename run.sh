#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYGAME_HIDE_SUPPORT_PROMPT=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OPENCODE_DISABLE_AUTOUPDATE=1 OPENCODE_DISABLE_MODELS_FETCH=1
export PATH="$PWD/research/runtime/opencode/node_modules/.bin:$PATH"
export CUDA_VISIBLE_DEVICES=""
python="${OTB_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
    echo "Install the controller dependencies or set OTB_PYTHON to a Python executable." >&2
    exit 2
fi
exec "$python" -B -m otb "$@"
