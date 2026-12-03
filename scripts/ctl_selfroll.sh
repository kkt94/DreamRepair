#!/bin/bash
# Control for self-rollout training: same extra training budget as self-rollout training, but on the clean training data.
# Teacher: 1,000 iterations from the same base teacher (2b_libero_cmd2v_action_conditioned iter 10000) on data/libero_cosmos2v (clean
# demonstrations and rollouts), batch 32; student: DMD2 300 iterations, as for dmd2_chain_all. Then the self-rollout ablation cells
# (black, noise, both frozen, clean) for OpenVLA-OFT and VLA-Adapter on Spatial and Goal with this world model and the same thresholds.
# usage: ctl_selfroll.sh <gpu> [wait-for file and line, e.g. log/gpu2_pigoal.out "GPU2 DONE"]
W=${DREAMREPAIR_HOME:?}; V=${VLA_HOME:?}; COS=$W/third_party/cosmos-predict2.5; G=$1; J=selfctl; E=$W/log/wm_$J; mkdir -p $E
[ -n "$2" ] && until grep -q "$3" "$W/$2" 2>/dev/null; do sleep 60; done
export HOME=${HOME:?}; cd $W; echo "[$(date +%T)] host $(hostname) gpu $G"
BASE=$W/log/cosmos_out/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_libero_cmd2v_action_conditioned/checkpoints/iter_000010000/model_ema_bf16.pt
( export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$V/hf_cache IMAGINAIRE_OUTPUT_ROOT=$W/log/cosmos_out WANDB_MODE=disabled PYTHONPATH= VLA_RL_DATA2V=$W/data/libero_cosmos2v/ VLA_RL_JOB=2b_$J VLA_RL_INIT=$BASE
  source $COS/.venv/bin/activate; cd $COS
  echo "[$(date +%T)] teacher"; torchrun --nproc_per_node=1 --master_port=12470 -m scripts.train --config=cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py -- experiment=ac_libero_cmd2v_2b_256 trainer.max_iter=1000 checkpoint.save_iter=1000 dataloader_train.batch_size=32 dataloader_train.num_workers=5 '~dataloader_train.dataloaders' job.wandb_mode=disabled > $E/teacher.log 2>&1 || { echo teacher failed; tail -3 $E/teacher.log | cut -c1-200; exit 1; }
  C=$W/log/cosmos_out/cosmos_predict2_action_conditioned/cosmos_predict_v2p5/2b_$J/checkpoints/iter_000001000; python ./scripts/convert_distcp_to_pt.py $C/model $C > /dev/null 2>&1 || { echo convert failed; exit 1; }
  export VLA_RL_TEACHER=$C/model_ema_bf16.pt VLA_RL_DMD2_JOB=dmd2_$J; echo "[$(date +%T)] student"
  torchrun --nproc_per_node=1 --master_port=12471 -m scripts.train --config=cosmos_predict2/_src/interactive/configs/registry_predict2p5.py -- experiment=dmd2_libero_cmd2v_2b_256 trainer.max_iter=300 checkpoint.save_iter=300 dataloader_train.batch_size=24 dataloader_train.num_workers=5 job.wandb_mode=disabled > $E/student.log 2>&1 || { echo student failed; tail -3 $E/student.log | cut -c1-200; exit 1; }
  C2=$W/log/cosmos_out/cosmos_interactive/cosmos3_interactive/dmd2_$J/checkpoints/iter_000000300; python ./scripts/convert_distcp_to_pt.py $C2/model $C2 > /dev/null 2>&1 || { echo convert failed; exit 1; }; echo "[$(date +%T)] student done" ) && TRAINED=1 || echo "[$(date +%T)] TRAINING FAILED, going on to the queue"
export WM=$W/log/cosmos_out/cosmos_interactive/cosmos3_interactive/dmd2_$J/checkpoints/iter_000000300/model_ema_bf16.pt
A=clean:auto,black:auto,noise:auto,freeze2:auto; X="--sharp 0.6,0.3 --act -1 --pfrac 0 --seed 0 --workers 16"
[ -n "$TRAINED" ] && for s in "libero_spatial LIBERO-Spatial-Pro spatial spatial" "libero_goal LIBERO-Goal-Pro goal35 goal"; do set -- $s
  echo "[$(date +%T)] eval oft $4"; RULE_TOOL=cam_guard20x bash scripts/rule_run.sh $G $1 $2 $3 $A 0-9 REV_selfctl_oft_$4 $X --vla oft
  echo "[$(date +%T)] eval adapter $4"; RULE_TOOL=cam_guard20x bash scripts/rule_run.sh $G $1 $2 $3 $A 0-9 REV_selfctl_ad_$4 $X
done
echo "[$(date +%T)] SELFCTL DONE"
# Then serve log/jobq_gpu2.txt forever: one command line at a time ({G} -> this GPU), under a workspace mkdir lock, so the main session can keep this GPU busy.
Q=$W/log/jobq_gpu2.txt; K=$W/log/jobq_gpu2.lockdir; touch $Q
while true; do
  until mkdir $K 2>/dev/null; do sleep 2; done; line=$(head -n 1 $Q); [ -n "$line" ] && sed -i 1d $Q; rmdir $K
  if [ -z "$line" ]; then sleep 60; continue; fi
  cmd=${line//\{G\}/$G}; echo "[$(date +%T)] start $cmd" | cut -c1-220; bash -c "$cmd" > /dev/null 2>&1; echo "[$(date +%T)] done"
done
