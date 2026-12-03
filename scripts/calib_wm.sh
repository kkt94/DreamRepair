#!/bin/bash
# Threshold tables for one suite and one world model from clean runs only (as suite_calib.sh, with the v20 rule and any VLA).
# usage: calib_wm.sh <gpu> <suite> <ckpt> <name> <wm .pt> [extra args, e.g. --vla oft]   -> log/stale/auto_cal_<name>_table{,2}.json
W=${DREAMREPAIR_HOME:?}; V=${VLA_HOME:?}; G=$1; S=$2; C=$3; N=$4; WMP=$5; shift 5
export CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $W/env/activate.sh libero >/dev/null 2>&1; cd $V/VLA-Adapter; rm -f $W/log/stale/calib_$N.json*
python $W/tools/cam_guard20.py --wm_ckpt $WMP --suite $S --ckpt outputs/$C --arms clean:cal2,clean:cal --episodes 20-24 --out $W/log/stale/calib_$N.json --thr 1000,1000 --workers 8 --act -1 --pfrac 0 "$@" > $W/log/stale/calib_$N.log 2>&1
python - <<PY
import json,re,numpy as np
W="$W";N="$N";t=open(f"{W}/log/stale/calib_{N}.log",errors="ignore").read();m=[l for l in t.splitlines() if l.startswith("clean:cal2")][0]
a=re.search(r"mismatch third p50 [\d.]+ p95 [\d.]+ p99 ([\d.]+), wrist p50 [\d.]+ p95 [\d.]+ p99 ([\d.]+)",m);b=re.search(r"moved-pixel third p50 [\d.]+ p95 [\d.]+ p99 ([\d.]+), wrist p50 [\d.]+ p95 [\d.]+ p99 ([\d.]+)",m);one={"0":float(a[1]),"1":float(a[2])};base={"0":float(b[1]),"1":float(b[2])}
d=json.load(open(f"{W}/log/stale/calib_{N}_table.json"));T={v:[float(x) for x in np.maximum.accumulate(np.maximum(np.array(d[v]),one[v]))] for v in "01"};T2={v:[base[v]*x/T[v][0] for x in T[v]] for v in "01"};json.dump(T,open(f"{W}/log/stale/auto_cal_{N}_table.json","x"));json.dump(T2,open(f"{W}/log/stale/auto_cal_{N}_table2.json","x"));print(N,"one",one,"moved",base,"T0",[round(x,1) for x in T["0"]][:8])
PY
echo "[$(date +%T)] CALIB DONE $N"
