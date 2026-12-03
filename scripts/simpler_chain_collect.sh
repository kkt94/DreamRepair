#!/bin/bash
# SimplerEnv chain data (tools/simpler_chain_collect.py) with the dmd2_fractal_sim student as the drawer. Waits until no
# cam_guard20s.py process is left (never touches it), starts its own GR00T servers as scripts/simpler_run.sh does, kills only those.
# usage: simpler_chain_collect.sh <gpu> <n_gr00t_servers> <out dir> [extra args for simpler_chain_collect.py]
W=${DREAMREPAIR_HOME:?}; V=${VLA_HOME:?}; G=$1; NS=$2; OUT=$3; shift 3; E=$W/log/wm_fractal_chain; mkdir -p $E
WM=$W/log/cosmos_out/cosmos_interactive/cosmos3_interactive/dmd2_fractal_sim/checkpoints/iter_000000500/model_ema_bf16.pt
while pgrep -f tools/cam_guard20s.py > /dev/null; do sleep 30; done; echo "[$(date +%T)] no cam_guard20s left"
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE=7310; PORTS=""; PIDS=""
for i in $(seq 0 $((NS - 1))); do P=$((BASE + i)); ss -ltn | grep -q ":$P " && { echo "port $P busy"; exit 1; }; PORTS="$PORTS${PORTS:+,}$P"
  ( source $W/env/activate_gr00t16.sh >/dev/null 2>&1; cd $V/simpler/Isaac-GR00T; exec python gr00t/eval/run_gr00t_server.py --model-path $GR00T16_FRACTAL_CKPT --embodiment-tag OXE_GOOGLE --use-sim-policy-wrapper --port $P > $E/collect.gr00t$i.log 2>&1 ) &
  PIDS="$PIDS $!"; done
echo "gr00t server pids:$PIDS ports $PORTS"
for i in $(seq 0 $((NS - 1))); do P=$((BASE + i)); for t in $(seq 1 120); do ss -ltn | grep -q ":$P " && break; sleep 5; done; done   # the server log is buffered: wait for its port
source $W/env/activate_simpler.sh >/dev/null 2>&1; cd $V/simpler/Isaac-GR00T
echo "[$(date +%T)] collect"; nice -n 10 python $W/tools/simpler_chain_collect.py --wm_ckpt $WM --out $OUT --gr00t_ports $PORTS "$@" > $E/collect.log 2>&1
kill $PIDS 2>/dev/null; echo "[$(date +%T)] COLLECT DONE"; tail -2 $E/collect.log | cut -c1-300
