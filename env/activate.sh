# usage: source $DREAMREPAIR_HOME/env/activate.sh [libero|liberoplus]   (default: libero)
# One venv; the simulator package (original LIBERO vs LIBERO-Plus, both import as `libero`) is chosen via PYTHONPATH.
VLA_ROOT=${VLA_HOME:?set VLA_HOME}
BENCH=${1:-libero}
case $BENCH in
  libero)     LIB_REPO=$VLA_ROOT/LIBERO ;;
  liberoplus) LIB_REPO=$VLA_ROOT/LIBERO-plus ;;
  *) echo "unknown benchmark '$BENCH' (libero|liberoplus)"; return 1 ;;
esac
source $VLA_ROOT/.venv/bin/activate
export PYTHONPATH=$LIB_REPO:$VLA_ROOT/VLA-Adapter
export LIBERO_CONFIG_PATH=$VLA_ROOT/env/$BENCH
export HF_HOME=$VLA_ROOT/hf_cache
export UV_CACHE_DIR=$VLA_ROOT/.uv_cache UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false
# torch defaults to 72 CPU threads here; small CPU ops (image normalize in the data path) then take ~200 ms
# instead of ~0.05 ms. Keep the OpenMP pool small.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# headless MuJoCo rendering on the GPU: the container ships only mesa EGL, so we use NVIDIA's EGL
# vendor library extracted from the matching driver runfile (580.95.05) into env/nvidia_egl.
export __EGL_VENDOR_LIBRARY_FILENAMES=$VLA_ROOT/env/nvidia_egl/10_nvidia.json
export LD_LIBRARY_PATH=$VLA_ROOT/env/nvidia_egl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
cd $VLA_ROOT/VLA-Adapter
echo "[vla env] bench=$BENCH libero=$LIB_REPO cwd=$(pwd) MUJOCO_GL=$MUJOCO_GL"
