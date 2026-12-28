#!/bin/bash
# Pod-side: install the pypto package (compiler) at 315c7572 into the isolated target, detached.
#   nohup setsid bash ~/v41-preval/pod_pypto_install.sh > ~/v41-preval/logs/pypto_install.log 2>&1 < /dev/null &
set -u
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
echo "=== install pypto from $SRC $(date) ==="
VENV=$HOME/pypto_build_venv
source $VENV/bin/activate
export PATH=$VENV/bin:$PATH
export CMAKE_BUILD_PARALLEL_LEVEL=32
python -m pip install --no-build-isolation --no-deps --target $TGT $SRC
echo "pypto_install_rc=$? $(date)"
deactivate
echo "=== verify $(date) ==="
PYTHONPATH=$TGT $PY -c "import pypto, simpler, pypto.language; from pypto.runtime import DeviceTensor, StackedDeviceTensor; print('pypto', pypto.__file__); print('simpler', simpler.__file__); print('IMPORTS_OK')" 2>&1 | grep -v Warning
ls $TGT | head -20
echo "PYPTO_INSTALL_DONE $(date)"
