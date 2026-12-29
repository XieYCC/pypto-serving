#!/bin/bash
# Pod-side stack refresh at the serving CI pin: pypto 315c7572 + simpler dc6cb311 + PTOAS v0.80.
# Builds into an isolated target under ~/v41-preval and never touches the existing deploy runtime.
# Launch detached (stdin closed so the ssh session returns):
#   nohup setsid bash ~/v41-preval/pod_stack_build.sh > ~/v41-preval/logs/stack_build.log 2>&1 < /dev/null &
set -u
: "${V41_WORKSPACE:?set the shared workspace path}"
H=$HOME/v41-preval
SRC=$H/pypto-315c
TGT=$H/pypto_runtime_315c
MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple
mkdir -p $H/logs $H/tmp
source ~/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=$HOME/pylib:$LD_LIBRARY_PATH
export PATH=/opt/buildtools/python-3.12.9/bin:$PATH
export TMPDIR=$H/tmp
PY=/opt/buildtools/python-3.12.9/bin/python3
ASSET_CP310=ptoas-0.80-cp310-cp310-manylinux_2_34_aarch64.whl
ASSET_CP312=ptoas-0.80-cp312-cp312-manylinux_2_34_aarch64.whl

echo "=== [1] PTOAS v0.80 cp312 from the PyPI mirror, digest checked against the GitHub release $(date) ==="
API_JSON=$H/tmp/ptoas_release.json
timeout 60 curl -s https://api.github.com/repos/hw-native-sys/PTOAS/releases/tags/v0.80 > $API_JSON
asset_digest() {
  $PY -c "import json,sys; rel=json.load(open(sys.argv[1])); print([a['digest'].split(':')[-1] for a in rel['assets'] if a['name']==sys.argv[2]][0])" $API_JSON "$1" 2>/dev/null
}
CP312_DIGEST=$(asset_digest $ASSET_CP312)
rm -rf $H/tmp/ptoas_dl && mkdir -p $H/tmp/ptoas_dl
timeout 300 $PY -m pip download --no-deps --only-binary :all: -i $MIRROR -d $H/tmp/ptoas_dl "ptoas==0.80" > $H/tmp/pip_ptoas.log 2>&1
WHL312=$(ls $H/tmp/ptoas_dl/$ASSET_CP312 2>/dev/null | head -1)
CP312_OK=no
if [ -n "$WHL312" ] && [ -n "$CP312_DIGEST" ] && [ "$(sha256sum $WHL312 | cut -d' ' -f1)" = "$CP312_DIGEST" ]; then
  CP312_OK=yes
  echo "cp312 wheel digest matches the GitHub release asset: $CP312_DIGEST"
  rm -rf $H/ptoas_venv_080
  $PY -m venv $H/ptoas_venv_080 && $H/ptoas_venv_080/bin/python -m pip install -q "$WHL312" 2>&1 | tail -1
  echo "cp312 venv ptoas: $($H/ptoas_venv_080/bin/ptoas --version 2>&1 | head -1)"
  sha256sum $H/ptoas_venv_080/bin/ptoas
else
  echo "CP312_DIGEST_MISMATCH: wheel=${WHL312:-none} expected=${CP312_DIGEST:-none} got=$(sha256sum $WHL312 2>/dev/null | cut -d' ' -f1)"
fi

echo "=== [2] BUILD pypto/simpler at 315c7572 / dc6cb311 $(date) ==="
VENV=$HOME/pypto_build_venv
source $VENV/bin/activate
python -c "import scikit_build_core, nanobind" 2>/dev/null || python -m pip install -q -i $MIRROR "scikit-build-core>=0.10.0" "nanobind>=2.0.0,<3" "cmake>=3.20"
[ -x $VENV/bin/ninja ] || python -m pip install -q --ignore-installed --only-binary :all: -i $MIRROR "ninja>=1.11.0"
[ -x $VENV/bin/ninja ] || cp "$V41_WORKSPACE/pypto_serving_deploy/ninja_bin/ninja" $VENV/bin/ninja 2>/dev/null
export PATH=$VENV/bin:$PATH
echo "ninja: $(ninja --version 2>&1)"
export CMAKE_BUILD_PARALLEL_LEVEL=32
rm -rf $TGT
python -m pip install --no-build-isolation --no-deps --config-settings "build.targets=build_package_a2a3" --target $TGT $SRC/runtime
RC=$?
if [ $RC -ne 0 ]; then
  echo "--- retry without build.targets ---"
  rm -rf $TGT
  python -m pip install --no-build-isolation --no-deps --target $TGT $SRC/runtime
  RC=$?
fi
echo "build_rc=$RC $(date)"
if [ $RC -eq 0 ]; then
  python -m pip install --no-build-isolation --no-deps --target $TGT $SRC
  RC2=$?
  echo "pypto_install_rc=$RC2 $(date)"
  python -m pip install -q -i $MIRROR --target $TGT "cloudpickle>=2.2" 2>&1 | tail -1
  RC=$((RC + RC2))
fi
deactivate

echo "=== [3] VERIFY $(date) ==="
PYTHONPATH=$TGT $PY -c "import pypto, simpler, pypto.language; from pypto.runtime import DeviceTensor, StackedDeviceTensor; print('pypto', pypto.__file__); print('simpler', simpler.__file__); print('IMPORTS_OK')" 2>&1 | grep -v Warning
ls $TGT | head -20
echo "BUILD_STATUS rc=$RC"

echo "=== [4] PTOAS v0.80 cp310 (the CI artifact), resumable download $(date) ==="
SHA=$(grep -E "^PTOAS_SHA256_AARCH64=" $SRC/toolchain/versions.env | cut -d= -f2 | tr -d "\r")
WHL=$H/$ASSET_CP310
URL=https://github.com/hw-native-sys/PTOAS/releases/download/v0.80/$ASSET_CP310
API_CP310=$(asset_digest $ASSET_CP310)
echo "versions.env=$SHA github_asset=${API_CP310:-unknown}"
for attempt in 1 2 3 4 5 6; do
  if [ -f $WHL ] && echo "$SHA  $WHL" | sha256sum -c - >/dev/null 2>&1; then break; fi
  curl -L --retry 2 --retry-delay 5 -C - --connect-timeout 20 --max-time 1500 -sS -o $WHL $URL
  echo "cp310 attempt $attempt: $(stat -c %s $WHL 2>/dev/null) bytes"
  sleep 3
done
CP310_OK=no
if [ -f $WHL ] && echo "$SHA  $WHL" | sha256sum -c - >/dev/null 2>&1; then
  CP310_OK=yes
  echo "cp310 wheel SHA256 matches toolchain/versions.env ($(stat -c %s $WHL) bytes)"
  rm -rf $H/ptoas-0.80-native && mkdir -p $H/ptoas-0.80-native/bin
  $PY - "$WHL" "$H/ptoas-0.80-native" <<'PYEOF'
import sys, zipfile
wheel, dest = sys.argv[1], sys.argv[2]
names = zipfile.ZipFile(wheel).namelist()
candidates = [n for n in names if n.rstrip("/").endswith("/ptoas") or n == "ptoas"]
print("wheel entries:", [n for n in names if n.split("/")[-1] == "ptoas"][:6])
zipfile.ZipFile(wheel).extract(candidates[0], dest)
print("extracted", candidates[0])
PYEOF
  BIN=$(find $H/ptoas-0.80-native -type f -name ptoas | head -1)
  cp "$BIN" $H/ptoas-0.80-native/bin/ptoas && chmod +x $H/ptoas-0.80-native/bin/ptoas
  echo "native ptoas from cp310: $($H/ptoas-0.80-native/bin/ptoas --version 2>&1 | head -1)"
  sha256sum $H/ptoas-0.80-native/bin/ptoas
else
  echo "CP310_UNAVAILABLE: download incomplete or SHA mismatch ($(stat -c %s $WHL 2>/dev/null) bytes)"
fi
if [ $CP310_OK = yes ] && [ $CP312_OK = yes ]; then
  cmp -s $H/ptoas-0.80-native/bin/ptoas $H/ptoas_venv_080/bin/ptoas && echo "NATIVE_BINARIES_IDENTICAL" || echo "NATIVE_BINARIES_DIFFER"
fi
echo "PTOAS_STATUS cp310=$CP310_OK cp312=$CP312_OK"
echo "STACK_BUILD_DONE build_rc=$RC $(date)"
