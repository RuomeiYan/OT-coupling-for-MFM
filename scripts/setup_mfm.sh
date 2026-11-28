#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
upstream="$repo_root/mfm"
overlay="$repo_root/upstream_overlay/ot_mfm"
overlay_destination="$upstream/ot_mfm"
requirements="$repo_root/mfm_reproduction/requirements-macos.txt"
venv="$repo_root/mfm_reproduction/.venv"
revision=d2c69c062e2cad32287b034d48d3f47e6fdf79be
python_bin="${PYTHON_BIN:-python3.11}"

if [[ ! -f "$overlay/run.py" || ! -f "$requirements" ]]; then
    printf '%s\n' 'Run this script from the complete experiment checkout.' >&2
    exit 1
fi

"$python_bin" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else "Python 3.11 is required.")'

if [[ ! -e "$upstream" ]]; then
    git clone https://github.com/albcab/mfm.git "$upstream"
    git -C "$upstream" checkout --detach "$revision"
fi
if [[ ! -e "$upstream/.git" ]] || [[ $(git -C "$upstream" rev-parse HEAD) != "$revision" ]]; then
    printf 'Expected an upstream checkout at %s with revision %s.\n' "$upstream" "$revision" >&2
    exit 1
fi
if ! git -C "$upstream" diff --quiet HEAD --; then
    printf 'The upstream checkout at %s has modified tracked files.\n' "$upstream" >&2
    exit 1
fi

if [[ -e "$overlay_destination" ]]; then
    if ! diff -rq -x __pycache__ "$overlay" "$overlay_destination"; then
        printf 'The existing overlay at %s differs from the bundled source.\n' "$overlay_destination" >&2
        exit 1
    fi
else
    cp -R "$overlay" "$overlay_destination"
fi

if [[ ! -e "$venv" ]]; then
    "$python_bin" -m venv "$venv"
fi
"$venv/bin/python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else "The existing virtual environment must use Python 3.11.")'
"$venv/bin/python" -m pip install -r "$requirements"
printf 'Experiment environment ready. Run with %s\n' "$venv/bin/python"
