#!/bin/bash
# Offline build of the pinned stack on Linux aarch64 with CPython 3.12, using only this bundle:
#   pypto 315c7572a629f06c0c80b16e05ecb0d4c8689f28 (+ 3rdparty/libbacktrace 6f8310e2, 3rdparty/msgpack-c 91990874)
#   simpler dc6cb311634f473dba18876740da1187ebe5f7c3 (pypto/runtime), pto-isa 0beeffddf404c17dc7ff26e88c3e90bee1e3413a
#   PTOAS v0.80 (cp312 aarch64 wheel, sha256 dec7d646a9c07d22b1e6a3d455cb901eedf7ef17e2f93942360474a3cd41f617)
# The two pip invocations are the recipe verified on cannlab (2026-12-28); everything else only wires the bundle.
# Usage: bash build_offline.sh [target-dir]      (default target: $HOME/v41-stack/pypto_runtime_315c)
# Env overrides: PY (python3.12), WORK, PTOAS_VENV, CANN_SETENV (path to CANN set_env.sh).
# Torch and torch_npu are NOT in this bundle: use the machine's serving interpreter that already has them.
# Pillow (the pyproject extra 'vision', required by the image preprocessing) is bundled and installed into $PY.
set -euo pipefail

BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-$HOME/v41-stack/pypto_runtime_315c}"
WORK="${WORK:-$HOME/v41-stack/work}"
PY="${PY:-python3.12}"
PTOAS_VENV="${PTOAS_VENV:-$HOME/v41-stack/ptoas_venv_080}"
CANN_SETENV="${CANN_SETENV:-}"
SIMPLER_COMMIT=dc6cb311634f473dba18876740da1187ebe5f7c3
ISA_COMMIT=0beeffddf404c17dc7ff26e88c3e90bee1e3413a

echo "== [0] bundle integrity $(date) =="
(cd "$BUNDLE" && sha256sum --quiet -c SHA256SUMS) && echo "bundle checksums OK"

echo "== [1] CANN and interpreter =="
if [ -z "$CANN_SETENV" ]; then
  for candidate in "$HOME/Ascend/ascend-toolkit/set_env.sh" /usr/local/Ascend/ascend-toolkit/set_env.sh \
                   /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/nnae/set_env.sh /opt/Ascend/ascend-toolkit/set_env.sh; do
    if [ -f "$candidate" ]; then CANN_SETENV="$candidate"; break; fi
  done
fi
if [ -z "$CANN_SETENV" ]; then echo "ERROR: CANN set_env.sh not found; export CANN_SETENV=<path>"; exit 1; fi
# shellcheck disable=SC1090
. "$CANN_SETENV"
"$PY" -c "import sys, platform; assert sys.version_info[:2] == (3, 12), sys.version; assert platform.machine() == 'aarch64', platform.machine(); print('python', sys.version.split()[0], platform.machine())"

echo "== [2] unpack sources $(date) =="
rm -rf "$WORK" "$TARGET" "$PTOAS_VENV"
mkdir -p "$WORK" "$HOME/v41-stack"
tar xzf "$BUNDLE/src/pypto-315c7572-src.tar.gz" -C "$WORK"
tar xzf "$BUNDLE/src/pto-isa-0beeffdd-src.tar.gz" -C "$WORK"
[ "$(tr -d '[:space:]' < "$WORK/pypto/runtime/pto_isa.pin")" = "$ISA_COMMIT" ] || { echo "ERROR: pto_isa.pin mismatch"; exit 1; }
grep -q "^PTOAS_VERSION=v0.80" "$WORK/pypto/toolchain/versions.env" || { echo "ERROR: versions.env does not pin PTOAS v0.80"; exit 1; }

echo "== [3] build venv from the bundled wheels (no index) $(date) =="
"$PY" -m venv "$WORK/build-venv"
"$WORK/build-venv/bin/python" -m pip install --no-index --find-links "$BUNDLE/wheels" pip setuptools wheel
"$WORK/build-venv/bin/python" -m pip install --no-index --find-links "$BUNDLE/wheels" \
  "scikit-build-core>=0.10.0" "nanobind>=2.0.0,<3" "cmake>=3.20" "ninja>=1.11.0"
PIP="$WORK/build-venv/bin/python -m pip"
export PATH="$WORK/build-venv/bin:$PATH"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
export TMPDIR="$WORK/tmp"
mkdir -p "$TMPDIR"
ninja --version

echo "== [4] build simpler (pypto/runtime) at $SIMPLER_COMMIT $(date) =="
$PIP install --no-build-isolation --no-deps --config-settings "build.targets=build_package_a2a3" --target "$TARGET" "$WORK/pypto/runtime"
echo "== [5] build pypto at 315c7572 $(date) =="
$PIP install --no-build-isolation --no-deps --target "$TARGET" "$WORK/pypto"
$PIP install --no-index --no-deps --find-links "$BUNDLE/wheels" --target "$TARGET" "cloudpickle>=2.2"

echo "== [6] PTOAS 0.80 venv $(date) =="
"$PY" -m venv "$PTOAS_VENV"
"$PTOAS_VENV/bin/python" -m pip install --no-index --no-deps "$BUNDLE/wheels/ptoas-0.80-cp312-cp312-manylinux_2_34_aarch64.whl"
"$PTOAS_VENV/bin/ptoas" --version

echo "== [7] pto-isa at the pin in simpler's managed location $(date) =="
mkdir -p "$TARGET/simpler_setup/_assets/build"
rm -rf "$TARGET/simpler_setup/_assets/build/pto-isa"
cp -r "$WORK/pto-isa" "$TARGET/simpler_setup/_assets/build/pto-isa"

echo "== [8] environment file $(date) =="
cat > "$HOME/v41-stack/env_stack.sh" <<EOF
# Source this before pypto-serving or the validation scripts.
. "$CANN_SETENV"
export PYTHONPATH="$TARGET:\$PYTHONPATH"
export PTOAS_ROOT="$PTOAS_VENV"
export PTO_ISA_ROOT="$TARGET/simpler_setup/_assets/build/pto-isa"
export PYPTO_CACHE=1
export PYPTO_CACHE_DIR="\${PYPTO_CACHE_DIR:-$HOME/v41-stack/pypto_cache}"
mkdir -p "\$PYPTO_CACHE_DIR"
export SIMPLER_OP_EXECUTE_TIMEOUT_US=400000000
export SIMPLER_STREAM_SYNC_TIMEOUT_MS=440000
export SIMPLER_SCHEDULER_TIMEOUT_MS=320000
EOF
# shellcheck disable=SC1091
. "$HOME/v41-stack/env_stack.sh"

echo "== [9] import check $(date) =="
"$PY" -c "import pypto, simpler, pypto.language, pypto.runtime; from pypto.runtime import DeviceTensor, StackedDeviceTensor; print('pypto', pypto.__file__); print('simpler', simpler.__file__)"
BUILD_COMMIT=$("$PY" -c "import _task_interface as t; print(getattr(t, '__build_commit__', None))")
echo "simpler build commit: $BUILD_COMMIT"
[ "$BUILD_COMMIT" = "$SIMPLER_COMMIT" ] || { echo "ERROR: simpler build commit is not $SIMPLER_COMMIT"; exit 1; }
"$PY" -c "from simpler_setup.pto_isa import ensure_pto_isa_root; root = ensure_pto_isa_root(); print('ISA_ROOT', root); assert root.endswith('pto-isa')"
"$PTOAS_ROOT/bin/ptoas" --version

echo "== [10] Pillow for the serving interpreter (pyproject extra 'vision') $(date) =="
"$PY" -m pip install --no-index --no-deps --find-links "$BUNDLE/wheels" "Pillow>=10"
"$PY" -c "import PIL; from PIL import Image, ImageOps; print('Pillow', PIL.__version__)"
echo "STACK_OK target=$TARGET ptoas_root=$PTOAS_ROOT $(date)"
