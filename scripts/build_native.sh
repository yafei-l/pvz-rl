#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PVZ_PYTHON:-.venv/bin/python}"
prepare=(--v17-5)
if ! printf '#include <format>
' | "${CXX:-c++}" -std=c++20 -E -x c++ - >/dev/null 2>&1; then
    prepare+=(--linux-fmt-compat)
fi
source_dir="$("$py" -m portable.prepare "${prepare[@]}")"
cmake -S "$source_dir" -B build/v17.5/native -G Ninja -DCMAKE_BUILD_TYPE=Release     -DBUILD_STATIC=OFF -DDO_FIX_BUGS=OFF -DPVZ_DEBUG=OFF
cmake --build build/v17.5/native --parallel "${PVZ_BUILD_JOBS:-4}"
