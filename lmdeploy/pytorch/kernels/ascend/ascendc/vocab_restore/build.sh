#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN environment before building}"
src=$(cd "$(dirname "$0")" && pwd)
build=${1:-"$src/build"}
cmake -S "$src" -B "$build" -DASC_DIR="$ASCEND_HOME_PATH/lib64/cmake" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j 4
install -m 755 "$build/libvocab_restore.so" "$src/libvocab_restore.so.tmp"
mv "$src/libvocab_restore.so.tmp" "$src/libvocab_restore.so"
