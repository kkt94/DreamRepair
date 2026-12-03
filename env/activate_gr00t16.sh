# usage: source $DREAMREPAIR_HOME/env/activate_gr00t16.sh
# GR00T N1.6 policy server (Isaac-GR00T branch n1d6) for SimplerEnv fractal. venv: .venv_gr00t16 (Python 3.10,
# torch 2.7.1+cu128, flash-attn 2.8.3.post1, transformers 4.51.3). Does not touch other venvs.
VLA_ROOT=${VLA_HOME:?set VLA_HOME}
SIMPLER_ROOT=$VLA_ROOT/simpler
source $VLA_ROOT/.venv_gr00t16/bin/activate
export PYTHONPATH=${DREAMREPAIR_HOME:?}/vla_tools${PYTHONPATH:+:$PYTHONPATH}
export HF_HOME=$VLA_ROOT/hf_cache
export UV_CACHE_DIR=$VLA_ROOT/.uv_cache UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# headless EGL through NVIDIA's vendor library (same as activate.sh / activate_robocasa.sh; the server itself does not render)
export __EGL_VENDOR_LIBRARY_FILENAMES=$VLA_ROOT/env/nvidia_egl/10_nvidia.json
export LD_LIBRARY_PATH=$VLA_ROOT/env/nvidia_egl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export GR00T16_FRACTAL_CKPT=$SIMPLER_ROOT/checkpoints/GR00T-N1.6-fractal   # nvidia/GR00T-N1.6-fractal @ 76d31ec
cd $SIMPLER_ROOT/Isaac-GR00T
echo "[gr00t16 env] cwd=$(pwd) branch=$(git branch --show-current) ckpt=$GR00T16_FRACTAL_CKPT"
