#!/usr/bin/env bash
# Sets the CUDA device-library paths that numba + cuFFTDx need, then runs python.
#
#   bash run.sh benchmark.py
#
# numba (for cuFFTDx via nvmath.device) loads libnvvm.so and libmathdx.so by bare
# name, so they must be on LD_LIBRARY_PATH. We locate them inside the active
# environment's site-packages (installed by the pip wheels in requirements.txt).
set -e
PY="${PYTHON:-python3}"

SITE="$("$PY" - <<'EOF'
import os, site, sys
cands = list(site.getsitepackages()) if hasattr(site, "getsitepackages") else []
cands += [site.getusersitepackages(), os.path.dirname(os.path.dirname(sys.executable)) + "/lib"]
for p in cands:
    if os.path.isdir(os.path.join(p, "nvidia")):
        print(p); break
EOF
)"
if [ -z "$SITE" ]; then echo "error: could not find the nvidia/ wheels; activate the venv and pip install -r requirements.txt"; exit 1; fi

NVVM="$SITE/nvidia/cuda_nvcc/nvvm"
CU12="$SITE/nvidia/cu12/lib"
# libmathdx ships as libmathdx.so.0 ; numba wants the unversioned name
[ -e "$CU12/libmathdx.so" ] || ln -sf "$CU12"/libmathdx.so.* "$CU12/libmathdx.so" 2>/dev/null || true

export LD_LIBRARY_PATH="$CU12:$NVVM/lib64:$LD_LIBRARY_PATH"
export NUMBA_CUDA_LIBDEVICE="$NVVM/libdevice"
export CUDA_HOME="$SITE/nvidia/cuda_nvcc"
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
exec "$PY" "$@"
