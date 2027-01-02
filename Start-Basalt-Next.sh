#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
export PYTHONUTF8=1 PYTHONNOUSERSITE=1
exec "${BASALT_PYTHON:-python3}" -B "$root/launch.py" "$@"
