#!/bin/bash
# SimplerEnv threshold tables from clean runs on the calibration episodes only (pick_coke_can positions between the official
# grid points; tools/simpler_guard_env.jobs_for "cal"). usage: simpler_calib.sh <gpu> <name> <n_gr00t_servers>   (env WM = student .pt)
W=${DREAMREPAIR_HOME:?}; G=$1; N=$2; NS=$3
TASKS=pick_coke_can bash $W/scripts/simpler_run.sh $G clean:cal2,clean:cal CAL_$N $NS --which cal --thr 1000,1000 --workers 12
python - <<PY
import json,re,numpy as np
W="$W";N="$N";t=open(f"{W}/log/stale/simpler_CAL_{N}.log",errors="ignore").read();m=[l for l in t.splitlines() if l.startswith("clean:cal2")][0]
a=re.search(r"mismatch third p50 [\d.]+ p95 [\d.]+ p99 ([\d.]+), wrist p50 [\d.]+ p95 [\d.]+ p99 ([\d.]+)",m);b=re.search(r"moved-pixel third p50 [\d.]+ p95 [\d.]+ p99 ([\d.]+), wrist p50 [\d.]+ p95 [\d.]+ p99 ([\d.]+)",m);one={"0":float(a[1]),"1":float(a[2])};base={"0":float(b[1]),"1":float(b[2])}
d=json.load(open(f"{W}/log/stale/simpler_CAL_{N}_table.json"));T={v:[float(x) for x in np.maximum.accumulate(np.maximum(np.array(d[v]),one[v]))] for v in "01"};T2={v:[base[v]*x/T[v][0] for x in T[v]] for v in "01"};json.dump(T,open(f"{W}/log/stale/auto_cal_simpler_{N}_table.json","x"));json.dump(T2,open(f"{W}/log/stale/auto_cal_simpler_{N}_table2.json","x"));print(N,"one",one,"moved",base,"T0",[round(x,1) for x in T["0"]][:10])
PY
