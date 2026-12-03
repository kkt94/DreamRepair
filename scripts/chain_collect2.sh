#!/bin/bash
# usage: chain_collect2.sh <gpu> <suite> <rlds> <ckpt> <wm dir/iter> <out dir> <episodes> <task ids or ""> [workers]
W=${DREAMREPAIR_HOME:?}; V=${VLA_HOME:?}
export CUDA_VISIBLE_DEVICES=$1 MUJOCO_EGL_DEVICE_ID=$1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $W/env/activate.sh libero >/dev/null 2>&1; cd $V/VLA-Adapter; python $W/tools/chain_collect.py --wm_ckpt $W/log/cosmos_out/cosmos_interactive/cosmos3_interactive/$5/model_ema_bf16.pt --suite $2 --rlds $3 --ckpt outputs/$4 --out $W/data/$6 --episodes $7 ${8:+--task_ids $8} --workers ${9:-3}
