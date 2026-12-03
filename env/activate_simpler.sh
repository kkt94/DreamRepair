# usage: source $DREAMREPAIR_HOME/env/activate_simpler.sh
# SimplerEnv (official, Google Robot / fractal) + GR00T N1.6 rollout client. venv: .venv_simpler (Python 3.10, sapien 2.2.2,
# numpy 1.26.4, gymnasium 0.29.1, torch 2.7.1+cu128 CPU-side only for gr00t imports). Does not touch other venvs.
VLA_ROOT=${VLA_HOME:?set VLA_HOME}
SIMPLER_ROOT=$VLA_ROOT/simpler
source $VLA_ROOT/.venv_simpler/bin/activate
export PYTHONPATH=${DREAMREPAIR_HOME:?}/vla_tools${PYTHONPATH:+:$PYTHONPATH}
export HF_HOME=$VLA_ROOT/hf_cache
export UV_CACHE_DIR=$VLA_ROOT/.uv_cache UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# headless EGL through NVIDIA's vendor library (same as activate.sh / activate_robocasa.sh; SAPIEN itself renders via Vulkan)
export __EGL_VENDOR_LIBRARY_FILENAMES=$VLA_ROOT/env/nvidia_egl/10_nvidia.json
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
# SAPIEN 2.2.2 renders through Vulkan. The container's /etc/vulkan/icd.d/nvidia_icd.json points at libGLX_nvidia.so.0,
# which is not installed, so we use the Vulkan ICD + ray-tracing/OptiX libs extracted from the matching driver runfile
# (580.95.05) in env/nvidia_vulkan. Restricting the loader to this ICD also prevents a silent fallback to the
# CPU rasterizer (mesa lavapipe) if the NVIDIA driver cannot be loaded.
export VK_ICD_FILENAMES=$VLA_ROOT/env/nvidia_vulkan/nvidia_icd.json
export VK_DRIVER_FILES=$VK_ICD_FILENAMES
export LD_LIBRARY_PATH=$VLA_ROOT/env/nvidia_vulkan/lib:$VLA_ROOT/env/nvidia_egl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MS2_SIM_LOG_LEVEL=${MS2_SIM_LOG_LEVEL:-error} MS2_RENDERER_LOG_LEVEL=${MS2_RENDERER_LOG_LEVEL:-warn}
export GR00T_ROOT=$SIMPLER_ROOT/Isaac-GR00T
export FRACTAL_SUBSET=$VLA_ROOT/data/fractal_lerobot_subset
cd $SIMPLER_ROOT/SimplerEnv
echo "[simpler env] cwd=$(pwd) VK_ICD_FILENAMES=$VK_ICD_FILENAMES"
