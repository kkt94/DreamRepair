#!/bin/bash
# SimplerEnv (Google Robot, GR00T N1.6) run of the v20 rule (tools/cam_guard20s.py).
# usage: simpler_run.sh <gpu> <arms> <tag> <n_gr00t_servers> [extra args: --which cal, --limit n, --table ..., --wm_ckpt ...]
# env: WM (student .pt), WM_EXP (experiment name for tools/wm_server.py), TASKS (default pick_coke_can,move_near)
W=${DREAMREPAIR_HOME:?}; V=${VLA_HOME:?}; G=$1; A=$2; TG=$3; NS=$4; shift 4
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE=$((6000 + (RANDOM % 200) * 10)); PORTS=""; PIDS=""
for i in $(seq 0 $((NS - 1))); do P=$((BASE + i)); PORTS="$PORTS${PORTS:+,}$P"
  ( source $W/env/activate_gr00t16.sh >/dev/null 2>&1; cd $V/simpler/Isaac-GR00T; exec python gr00t/eval/run_gr00t_server.py --model-path $GR00T16_FRACTAL_CKPT --embodiment-tag OXE_GOOGLE --use-sim-policy-wrapper --port $P > $W/log/stale/simpler_$TG.gr00t$i.log 2>&1 ) &
  PIDS="$PIDS $!"; done
for P in ${PORTS//,/ }; do for t in $(seq 1 240); do (echo > /dev/tcp/127.0.0.1/$P) 2>/dev/null && break; sleep 5; done; done  # the server does not flush "Server is ready"; wait for its port
source $W/env/activate_simpler.sh >/dev/null 2>&1; cd $V/simpler/Isaac-GR00T; rm -f $W/log/stale/simpler_$TG.json*
python $W/tools/cam_guard20s.py --wm_ckpt ${WM:-none} --suite simpler --ckpt none --arms $A --episodes 0-0 --task_ids ${TASKS:-pick_coke_can,move_near} --out $W/log/stale/simpler_$TG.json --gr00t_ports $PORTS --workers 8 --sharp 0.6,0.3 --act -1 --pfrac 0 "$@" > $W/log/stale/simpler_$TG.log 2>&1
kill $PIDS 2>/dev/null; echo "[$(date +%T)] SIMPLER DONE $TG"; grep -aE '^[a-z0-9]+:[a-z0-9]+:' $W/log/stale/simpler_$TG.log | cut -c1-160
