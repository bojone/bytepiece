#!/usr/bin/env bash
# Sanitizer runner for BytePiece on Linux with GCC (works from any CWD).
# Builds the extension with ASan + UBSan to run Python stress suites, then compiles
# standalone C++ harnesses for LeakSanitizer and 16-thread ThreadSanitizer checks.
#
# Blogs:
# - https://kexue.fm/archives/9752

set -euo pipefail

PY="${PYTHON:-python3}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${BYTEPIECE_WORK:-$(dirname "$REPO")/tmp}"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

# Resolve the installed wheel and absolutize PYTHONPATH before changing CWD, so an
# uncompiled ./bytepiece/ source tree never shadows the installed package.
RESOLVE='
import os, sys
from pathlib import Path
sys.path = [p for p in sys.path if p not in ("", os.getcwd())]
paths = [str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
print(os.pathsep.join(paths))
'
ABS_PYTHONPATH="$(cd "$BUILD" && $PY -c "$RESOLVE")"
PKG_DIR="$(cd "$BUILD" && PYTHONPATH="$ABS_PYTHONPATH" $PY -c \
    'import bytepiece, pathlib; print(pathlib.Path(bytepiece.__file__).parent)')"

PY_INC="$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
EXT_SUFFIX="$($PY -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PY_LIBDIR="$($PY -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
PY_LDVER="$($PY -c 'import sysconfig; print(sysconfig.get_config_var("LDVERSION"))')"
CXXFLAGS="-O1 -g -std=c++17 -fno-omit-frame-pointer -I$PY_INC"

echo "=== 1. ASan + UBSan on Python test suites ==="
mkdir -p "$BUILD/asan"
cp -r "$PKG_DIR" "$BUILD/asan/"
g++ $CXXFLAGS -fsanitize=address,undefined -shared -fPIC \
    "$REPO/bytepiece/_core.cpp" -o "$BUILD/asan/bytepiece/_core$EXT_SUFFIX"
export LD_PRELOAD="$(g++ -print-file-name=libasan.so)"
export PYTHONMALLOC=malloc ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1
(
    cd "$BUILD"
    for suite in stress_fuzz.py test_audit_round2.py test_all_params.py test_full_api.py test_sampling.py test_high_order.py; do
        PYTHONPATH="$BUILD/asan${ABS_PYTHONPATH:+:$ABS_PYTHONPATH}" \
            $PY "$REPO/tests/$suite" > "$BUILD/asan_$suite.log" 2>&1 || {
                cat "$BUILD/asan_$suite.log"
                exit 1
            }
        echo "  PASS $suite"
    done
)
unset LD_PRELOAD

echo "=== 2. LeakSanitizer on pure C++ engine ==="
g++ $CXXFLAGS -fsanitize=address,leak "$REPO/tests/sanitizers/leak_pure_cpp.cpp" \
    -o "$BUILD/leak_pure_cpp" -L"$PY_LIBDIR" -lpython"$PY_LDVER" -Wl,-rpath,"$PY_LIBDIR" -lpthread
ASAN_OPTIONS=detect_leaks=1 "$BUILD/leak_pure_cpp"

echo "=== 3. ThreadSanitizer on 16-thread concurrent encode ==="
g++ $CXXFLAGS -fsanitize=thread "$REPO/tests/sanitizers/tsan_mt.cpp" \
    -o "$BUILD/tsan_mt" -L"$PY_LIBDIR" -lpython"$PY_LDVER" -Wl,-rpath,"$PY_LIBDIR" -lpthread
if [ -f "$WORK/models/stats_240k.bpk" ]; then
    "$BUILD/tsan_mt" "$WORK/models/stats_240k.bpk"
else
    "$BUILD/tsan_mt"
fi

echo "ALL SANITIZER CHECKS PASSED!"
