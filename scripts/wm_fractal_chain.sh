#!/bin/bash
# SimplerEnv chain world model, mirroring scripts/chain_wm2.sh / 2b_chain_all (teacher 1000 iters on the chain samples only,
# per-GPU batch 32; student 300 iters, per-GPU batch 16) on ONE GPU: teacher init = 2b_fractal_sim iter 10000, data =
# data/fractal_chain (tools/simpler_chain_collect.py). Only the final checkpoints are saved (save_iter = max_iter).
# If a batch does not fit, the stage is retried once with half the batch (stated in the log).
# usage: wm_fractal_chain.sh <gpu> [teacher iters 1000] [teacher batch 32] [student iters 300] [student batch 16]
W=${DREAMREPAIR_HOME:?}; V=${VLA_HOME:?}; COS=$W/third_party/cosmos-predict2.5; E=$W/log/wm_fractal_chain; mkdir -p $E
IT=${2:-1000}; TB=${3:-32}; SI=${4:-300}; SB=${5:-16}
export HF_HOME=$V/hf_cache IMAGINAIRE_OUTPUT_ROOT=$W/log/cosmos_out WANDB_MODE=disabled PYTHONPATH= CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLA_RL_DATA2V=${CHAIN_DATA:-$W/data/fractal_chain}/ VLA_RL_JOB=2b_fractal_chain VLA_RL_INIT=$W/log/cosmos_out/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_fractal_sim/checkpoints/iter_000010000/model_ema_bf16.pt
source $COS/.venv/bin/activate; cd $COS
for t in $(seq 1 40); do [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 122880 ] && break; sleep 30; done; echo "[$(date +%T)] GPU free MiB: $(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits) (waits at most 20 min for >= 120 GB)"
teach() { torchrun --nproc_per_node=1 --master_port=12395 -m scripts.train --config=cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py -- experiment=ac_libero_cmd2v_2b_256 trainer.max_iter=$IT checkpoint.save_iter=$IT dataloader_train.batch_size=$1 dataloader_train.num_workers=5 '~dataloader_train.dataloaders' job.wandb_mode=disabled > $E/teacher_b$1.log 2>&1; }
echo "[$(date +%T)] teacher ($IT iters, batch $TB)"; teach $TB || { echo "teacher batch $TB failed: $(grep -m1 -oE 'OutOfMemoryError|Error[^|]{0,80}' $E/teacher_b$TB.log)"; TB=$((TB / 2)); echo "[$(date +%T)] teacher retry batch $TB"; teach $TB || { echo teacher failed; exit 1; }; }
C=$W/log/cosmos_out/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_fractal_chain/checkpoints/$(printf iter_%09d $IT); python ./scripts/convert_distcp_to_pt.py $C/model $C > /dev/null 2>&1 || { echo convert failed; exit 1; }
export VLA_RL_TEACHER=$C/model_ema_bf16.pt VLA_RL_DMD2_JOB=dmd2_fractal_chain
stud() { torchrun --nproc_per_node=1 --master_port=12396 -m scripts.train --config=cosmos_predict2/_src/interactive/configs/registry_predict2p5.py -- experiment=dmd2_libero_cmd2v_2b_256 trainer.max_iter=$SI checkpoint.save_iter=$SI dataloader_train.batch_size=$1 dataloader_train.num_workers=5 job.wandb_mode=disabled > $E/student_b$1.log 2>&1; }
echo "[$(date +%T)] student ($SI iters, batch $SB)"; stud $SB || { echo "student batch $SB failed: $(grep -m1 -oE 'OutOfMemoryError|Error[^|]{0,80}' $E/student_b$SB.log)"; SB=$((SB / 2)); echo "[$(date +%T)] student retry batch $SB"; stud $SB || { echo student failed; exit 1; }; }
C2=$W/log/cosmos_out/cosmos_interactive/cosmos3_interactive/dmd2_fractal_chain/checkpoints/$(printf iter_%09d $SI); python ./scripts/convert_distcp_to_pt.py $C2/model $C2 > /dev/null 2>&1 || { echo convert failed; exit 1; }
echo "[$(date +%T)] FRACTAL CHAIN DONE: $C2/model_ema_bf16.pt"
