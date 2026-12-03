"""
Execution correction (intent-tracking feedback, decision "relative_res2") ported to SimplerEnv Google Robot / GR00T N1.6
fractal. Forward model and calibration from the Fractal TRAINING demonstrations only (vla/data/fractal_lerobot_subset,
LeRobot v2.0 conversion of fractal20220817_data); no SimplerEnv rollout and no evaluation episode is used for anything.
CPU only (torch CPU). tools/intent_mlp.py is imported, never edited.

Differences from the LIBERO model (intent_mlp.features / fit):
  * no joint feature: the Fractal data has no joint positions (RT-1 logs only the tool pose), so the joint block of
    intent_mlp.features is passed as an empty array (sin/cos of 0 values -> 0 columns). Features = command (7) + the 3
    previous commands (21) + eef rotation matrix (9) + eef position (3) + gripper closedness (1) = 41.
  * action units: LIBERO actions are normalized OSC offsets (intent_mlp.cmd_of multiplies by output_max 0.05 / 0.5).
    SimplerEnv's Google Robot controller takes PHYSICAL units (m, rad; normalize_action=False, no clipping). The adapter
    expresses an action in the controller's declared action space, a_norm = a / ACTION_SCALE with ACTION_SCALE =
    (1, 1, 1, pi/2, pi/2, pi/2, 1) (pos_lower/upper = -1/+1 "dummy limit", rot_bound = pi/2; ManiSkill2_real2sim
    agents/configs/google_robot/defaults.py:168-175), so IntentFeedbackMLP runs unchanged: its [-1, 1] clip becomes the
    controller's own declared bound (never binding on Fractal data: max |translation| 1.09 m, max |rotation| 1.49 rad),
    cmd_of(a_norm) is a fixed linear rescaling of the physical command (the network standardizes its inputs anyway), and
    realization_gain is fit, exactly as intent_mlp.fit, as the regression of the realized motion on cmd7, so the rate
    term e / W / (realization_gain * unit) is in the same a_norm units the class adds it to.
  * rotation command: GR00T outputs (roll, pitch, yaw) and its SimplerEnv client puts these three numbers directly into
    the controller's axis-angle slot (gr00t/eval/sim/SimplerEnv/simpler_env.py step); SimplerEnv's own system
    identification also treats the Google Robot rotation_delta as axis-angle (SimplerEnv tools/sysid/sysid.py:76-84).
    The model therefore uses the three numbers as they are (what the policy emits and what the simulator receives).
    On the 500 demos, the realized base-frame rotation vector one step later has median cos 0.992 with the numbers read
    as a rotation vector, 0.990 read as xyz Euler angles.
  * frames: controller frame "ee_align" (pd_ee_pose.py:202-205) = translation in the robot base frame, rotation delta
    left-multiplied in base axes about the TCP, from the CURRENT measured TCP pose (use_target=False, :111). The demo
    targets are computed in the same convention (base-frame position difference; (R_t+1 R_t^-1).as_rotvec()).
  * state: Fractal observation.state = base_pose_tool_reached (TCP in robot base: xyz + quat xyzw) + gripper_closed
    (0 open .. 1 closed). In SimplerEnv the same quantities come from obs["agent"]["eef_pos"] (tools/
    simpler_eef_pos_patch.py: TCP in link_base, quat wxyz, 1 - closedness), converted by SimplerIntentFeedback.update_eef.
  * gripper command: the policy's own convention (Fractal action[6]: 1 = open, 0 = close), BEFORE GR00T's client turns
    it into SimplerEnv's relative sticky command. The correction never changes it.

Window W. intent_mlp's relative decisions use W = the number of actions the policy executes open-loop per query.
GR00T N1.6 fractal predicts 8 actions per query (processor_config action delta_indices 0..7), but its published
SimplerEnv protocol executes ONE (examples/SimplerEnv/README.md: rollout_policy.py --n_action_steps 1; replan every 3 Hz
step). So the faithful window for the published protocol is W = 1, and with W = 1 the decision degenerates: lam = 1 - 1/W
= 0, every accumulator holds only the last step; the trust comparison (_unexplained with n = 1 is 0 for both predictors)
always trusts, the resolution is 0, k is a one-sample ratio and the rate term cancels the whole last-step residual
(see `replay`). W = 8 is the window when GR00T executes its whole chunk (--n_action_steps 8). Both calibrations are
written; the evaluation harness (tools/simpler_eval.py) refuses a calibration whose window differs from its
--n_action_steps.

Warm-up: SimplerEnv's evaluators (official maniskill2_evaluator.py and GR00T's rollout) query the policy right after
env.reset(); there is no LIBERO-style 10-step dummy warm-up, so the warm-up branch of relative_res2_wrd (model_warmup,
model_settle, onset restart, undo) has nothing to act on, and after the onset wrd IS relative_res2. relative_res2 is the
applicable decision.

usage (CPU only; .venv_simpler or .venv):
  python tools/simpler_intent.py fit --out evals/calibration/simpler_fractal          # writes .pt, _fit.json, _relres2_w{1,8}.json
  python tools/simpler_intent.py replay --cal evals/calibration/simpler_fractal_relres2_w8.json   # detection on held-out demos
"""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intent_mlp as IM  # noqa: E402

DATA = os.path.join(os.environ["VLA_HOME"], "data/fractal_lerobot_subset")
ACTION_SCALE = np.array([1.0, 1.0, 1.0, np.pi / 2, np.pi / 2, np.pi / 2, 1.0])
NO_JOINTS = np.zeros(0)
HOLDOUT = 0.12          # intent_mlp.fit's rule: rng(0) permutation of the episodes, first 12% held out
GR00T_CHUNK = 8         # actions predicted per GR00T N1.6 fractal query
PUBLISHED_N_ACTION_STEPS = 1


def to_norm(a):
    """physical SimplerEnv / Fractal action (7) -> controller-declared action space (gripper unchanged)"""
    return np.asarray(a, dtype=np.float64) / ACTION_SCALE


def from_norm(a):
    return np.asarray(a, dtype=np.float64) * ACTION_SCALE


def rot_from_xyzw(q):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_quat(np.asarray(q, dtype=np.float64))


def load_fractal(root=DATA):
    """Per episode (sorted by episode index): dict(ep, task, X [T-1, 41], Y [T-1, 6], s [T, 8], a [T, 7])."""
    import pandas as pd
    from scipy.spatial.transform import Rotation as Rot
    out = []
    for f in sorted(glob.glob(os.path.join(root, "data/chunk-*/episode_*.parquet"))):
        d = pd.read_parquet(f, columns=["observation.state", "action", "episode_index", "task_index"])
        s = np.stack(d["observation.state"].values).astype(np.float64)
        a = np.stack(d["action"].values).astype(np.float64)
        if len(s) < 2:
            continue
        R = Rot.from_quat(s[:, 3:7])
        cmds = [IM.cmd_of(to_norm(x)) for x in a[:-1]]
        X, lags = [], [np.zeros(7)] * 3
        for t in range(len(cmds)):
            X.append(IM.features(cmds[t], lags, R[t].as_matrix(), s[t, :3], s[t, 7:8], NO_JOINTS))
            lags = [cmds[t]] + lags[:2]
        Y = np.hstack([s[1:, :3] - s[:-1, :3], (R[1:] * R[:-1].inv()).as_rotvec()])
        out.append(dict(ep=int(d["episode_index"].iloc[0]), task=int(d["task_index"].iloc[0]), X=np.asarray(X), Y=Y, s=s, a=a))
    out.sort(key=lambda e: e["ep"])
    return out


def split(D, holdout=HOLDOUT):
    rng = np.random.default_rng(0)
    order = rng.permutation(len(D))
    n_ho = int(len(D) * holdout)
    return order[:n_ho], order[n_ho:]


def _r2(P, Y, mean, sl):
    return float(1 - ((P[:, sl] - Y[:, sl]) ** 2).sum() / ((Y[:, sl] - mean[sl]) ** 2).sum())


def fit(out, root=DATA, epochs=60):
    """intent_mlp.fit's procedure (same network, normalisation, optimiser, seed, batch, epochs, split rule) on the
    Fractal demos without the joint feature. Writes <out>.pt, <out>_fit.json and the relative_res2 calibrations
    <out>_relres2_w1.json (published GR00T protocol, n_action_steps 1) and <out>_relres2_w8.json (n_action_steps 8).
    All files exclusive (never overwritten)."""
    import torch
    paths = {k: out + suf for k, suf in (("pt", ".pt"), ("fit", "_fit.json"), ("w1", "_relres2_w1.json"), ("w8", "_relres2_w8.json"))}
    for p in paths.values():
        assert not os.path.exists(p), f"{p} exists (never overwritten)"
    D = load_fractal(root)
    ho, tr = split(D)
    Xtr = np.concatenate([D[i]["X"] for i in tr]); Ytr = np.concatenate([D[i]["Y"] for i in tr])
    Xho = np.concatenate([D[i]["X"] for i in ho]); Yho = np.concatenate([D[i]["Y"] for i in ho])
    mu, sd, ysd = Xtr.mean(0), Xtr.std(0) + 1e-8, Ytr.std(0) + 1e-8
    torch.manual_seed(0)
    net = IM.make_net(Xtr.shape[1]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); Yt = torch.tensor(Ytr / ysd, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]; loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with open(paths["pt"], "xb") as f:
        torch.save({"state": net.state_dict(), "d_in": Xtr.shape[1], "mu": mu, "sd": sd, "ysd": ysd}, f)
    model = IM.Model(paths["pt"])
    P_ho, P_tr = model(Xho), model(Xtr)
    Ymean = Ytr.mean(0)
    cal = {"mode": "intent_mlp", "model": os.path.abspath(paths["pt"]), "dataset": "fractal20220817_data_lerobot subset (500 episodes)",
           "data_root": os.path.abspath(root), "n_train_episodes": int(len(tr)), "n_heldout_episodes": int(len(ho)),
           "n_train_steps": int(len(Xtr)), "n_heldout_steps": int(len(Xho))}
    diag = {"heldout_episode_index": sorted(int(D[i]["ep"]) for i in ho), "per_dim_heldout_r2": {}, "identity_model": {}}
    names = ["x", "y", "z", "rx", "ry", "rz"]
    for j, n in enumerate(names):
        diag["per_dim_heldout_r2"][n] = _r2(P_ho, Yho, Ymean, slice(j, j + 1))
    for g, sl, _ in IM.GROUPS:
        x = Xtr[:, sl]
        rg = float((x * Ytr[:, sl]).sum() / (x * x).sum())
        cal[g] = {"realization_gain": rg, "k_clip": [0.25, 4.0], "heldout_r2": _r2(P_ho, Yho, Ymean, sl),
                  "train_r2": _r2(P_tr, Ytr, Ymean, sl)}
        # model-free reference: realized motion = realization_gain * this step's command (intent_mlp.IdentityModel)
        Pid = IM.IdentityModel(rg if g == "T" else 1.0, rg if g == "R" else 1.0)(Xho)
        diag["identity_model"][g] = {"heldout_r2": _r2(Pid, Yho, Ymean, sl)}
        diag["identity_model"][g]["physical_realization_ratio"] = rg * (0.05 if g == "T" else 0.5) * (1.0 if g == "T" else 1 / (np.pi / 2))
    source = ("training demonstrations of fractal20220817_data (LeRobot subset, 500 episodes) only; held-out split by "
              "episode (rng(0) permutation, first 12%); no SimplerEnv rollout and no evaluation episode")
    with open(paths["fit"], "x") as f:
        json.dump({"source": source, "feedback": cal, "diagnostics": diag}, f, indent=1)
    common = {
        "embodiment": "SimplerEnv google_robot_static, controller arm_pd_ee_delta_pose_align_interpolate_by_planner (frame ee_align)",
        "policy": "GR00T N1.6 fractal (nvidia/GR00T-N1.6-fractal), action keys x,y,z,roll,pitch,yaw,gripper",
        "features": "intent_mlp.features with joints = [] (no joint positions in Fractal): cmd7 + 3 lags + R(9) + pos(3) + gripper closedness(1) = 41",
        "action_scale": ACTION_SCALE.tolist(),
        "action_scale_source": "controller declared action space: pos +-1.0 (dummy limit, normalize_action=False), rot_bound pi/2 "
                               "(ManiSkill2_real2sim agents/configs/google_robot/defaults.py:168-175); IntentFeedbackMLP sees a / action_scale",
        "action_convention": "physical m / rad; rotation numbers = GR00T roll,pitch,yaw passed as the controller's axis-angle (base axes, about the TCP); "
                             "gripper = policy convention (1 open, 0 close) before GR00T's sticky relative mapping; never corrected",
        "state_convention": "eef_pos patch: TCP in link_base (xyz, quat wxyz), gripper closedness = 1 - eef_pos[7]; matches Fractal observation.state",
        "baseline": "model-free: the policy's commanded offset (cmd7[:6] of a / action_scale, before the correction), with its own scale and offset over the window",
        "warmup": "none in SimplerEnv (policy queried right after reset); relative_res2 = relative_res2_wrd after its onset",
    }
    written = {}
    for key, W, src in (("w1", 1, "published GR00T N1.6 fractal SimplerEnv protocol: rollout_policy.py --n_action_steps 1 (one of the 8 "
                                   "predicted actions executed per query). W = 1 makes every relative_res2 statistic a single-step quantity "
                                   "(lam = 0): trust always true, resolution 0, one-sample k, full last-step rate cancellation"),
                        ("w8", 8, "GR00T N1.6 fractal action chunk executed open-loop: --n_action_steps 8 (processor_config action delta_indices "
                                  "0..7); only valid for runs that execute the whole chunk")):
        rc = IM.relative_cal(cal, window=W, decision="relative_res2")
        rc.update(common, window_source=src, relative_base=os.path.abspath(paths["fit"]))
        rc.pop("relative_removed", None)   # nothing was fitted that could be removed (no demo thresholds in this fit)
        with open(paths[key], "x") as f:
            json.dump({"source": source + "; relative_res2 decision (forward model and realization gains only)", "feedback": rc}, f, indent=1)
        written[key] = paths[key]
    print(json.dumps({"T": cal["T"], "R": cal["R"], "diagnostics": {k: v for k, v in diag.items() if k != "heldout_episode_index"},
                      "files": dict(paths)}, indent=1))


class SimplerIntentFeedback:
    """intent_mlp.IntentFeedbackMLP for a SimplerEnv Google Robot rollout with a GR00T fractal policy.

    per episode:   fb.reset(); fb.update_eef(obs["agent"]["eef_pos"])            (right after env.reset)
    per env step:  a_exec = fb.correct(a_policy)                                  (a_policy = [x,y,z,roll,pitch,yaw,gripper]
                   ... GR00T gripper post-processing on a_exec[6], env.step ...    in the policy's own convention)
                   fb.update_eef(obs["agent"]["eef_pos"])
    correct() is called for every executed action of a chunk (as parallel_eval does per LIBERO env step).
    update(R, pos, grip) takes a scipy Rotation (TCP in base), position (3) and gripper closedness (scalar or (1,))."""

    def __init__(self, cal, torch_threads=1):
        if torch_threads:   # a 41->256->256->6 MLP on 2 rows: many intra-op threads cost ~650 ms / step on a loaded 72-core host, 1 thread ~2 ms
            import torch
            torch.set_num_threads(int(torch_threads))
        if isinstance(cal, str):
            cal = json.loads(open(cal).read())["feedback"]
        assert cal.get("mode") == "intent_mlp" and "action_scale" in cal, "need a simpler_intent calibration"
        assert cal.get("decision") in ("relative", "relative_prop", "relative_res", "relative_res2", "relative_res3"), \
            f"decision {cal.get('decision')!r} needs warm-up models (LIBERO only) or is not threshold-free"
        self.cal = cal
        self.scale = np.asarray(cal["action_scale"], dtype=np.float64)
        self.fb = IM.IntentFeedbackMLP(cal, cal["model"])
        self.window = int(cal["window"])

    def reset(self):
        self.fb.reset()

    @property
    def fired(self):
        return dict(self.fb.fired)

    def update(self, R, pos, grip):
        self.fb.update(R, np.asarray(pos, dtype=np.float64), np.atleast_1d(np.asarray(grip, dtype=np.float64)), NO_JOINTS)

    def update_eef(self, eef_pos):
        e = np.asarray(eef_pos, dtype=np.float64)
        self.update(rot_from_xyzw(np.r_[e[4:7], e[3]]), e[:3], 1.0 - e[7])

    def correct(self, action):
        a = np.asarray(action, dtype=np.float64)
        out = self.fb.correct(a / self.scale) * self.scale
        out[6] = a[6]
        return out


def replay(cal_path, root=DATA, drift_T=0.005, drift_R=np.deg2rad(1.0), gain=0.5):
    """Detection check on the HELD-OUT demos (open loop: the recorded motion does not respond to the correction).
    nominal: recorded motion; gain: every realized step scaled by `gain`; drift: a constant base-frame offset added to
    every realized step (drift_T m / drift_R rad, along +x / about +z). Reports per condition the fraction of steps on
    which the correction changed the arm command and the mean |change| / |command| (a_norm units)."""
    from scipy.spatial.transform import Rotation as Rot
    cal = json.loads(open(cal_path).read())["feedback"]
    D = load_fractal(root)
    ho, _ = split(D)
    res = {}
    keys = ("gain_T", "gain_R", "rate_T", "rate_R", "steps")
    for cond in ("nominal", "gain", "drift"):
        fb = SimplerIntentFeedback(cal)
        n = ch = 0; dT, dR = [], []; fired = dict.fromkeys(keys, 0)
        for i in ho:
            s, a = D[i]["s"], D[i]["a"]
            R = Rot.from_quat(s[:, 3:7]); pos = s[:, :3].copy()
            fb.reset()
            Rc, pc = R[0], pos[0].copy()
            fb.update(Rc, pc, s[0, 7])
            for t in range(len(s) - 1):
                ac = fb.correct(a[t])
                d = ac[:6] - a[t, :6]
                n += 1; ch += bool(np.any(np.abs(d) > 1e-12))
                dT.append(np.linalg.norm(d[:3])); dR.append(np.linalg.norm(d[3:6]))
                dp = pos[t + 1] - pos[t]; dr = (R[t + 1] * R[t].inv()).as_rotvec()
                if cond == "gain":
                    dp, dr = gain * dp, gain * dr
                elif cond == "drift":
                    dp, dr = dp + np.array([drift_T, 0, 0]), dr + np.array([0, 0, drift_R])
                pc = pc + dp; Rc = Rot.from_rotvec(dr) * Rc
                fb.update(Rc, pc, s[t + 1, 7])
            for k in keys:
                fired[k] += fb.fired.get(k, 0)
        dT, dR = np.asarray(dT), np.asarray(dR)
        res[cond] = {"steps": n, "changed_fraction": ch / n,
                     "mean_abs_change_T_cm": float(100 * dT.mean()), "mean_abs_change_R_deg": float(np.rad2deg(dR.mean())),
                     "p90_abs_change_T_cm": float(100 * np.percentile(dT, 90)), "p90_abs_change_R_deg": float(np.rad2deg(np.percentile(dR, 90))),
                     "fired_per_step": {k: fired[k] / max(fired["steps"], 1) for k in keys[:4]}}
    a_all = np.concatenate([D[i]["a"][:-1] for i in ho])
    ref = {"mean_abs_command_T_cm": float(100 * np.linalg.norm(a_all[:, :3], axis=1).mean()),
           "mean_abs_command_R_deg": float(np.rad2deg(np.linalg.norm(a_all[:, 3:6], axis=1).mean()))}
    print(json.dumps({"cal": os.path.abspath(cal_path), "window": cal["window"], "gain": gain, "drift_T_m_per_step": drift_T,
                      "drift_R_rad_per_step": float(drift_R), "heldout_episodes": len(ho), "reference": ref, "result": res}, indent=1))
    return res


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fit", "replay"])
    p.add_argument("--out", help="fit: output prefix (exclusive)")
    p.add_argument("--cal", help="replay: calibration json")
    p.add_argument("--data", default=DATA)
    a = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only (set before torch is imported)
    if a.cmd == "fit":
        fit(a.out, a.data)
    else:
        replay(a.cal, a.data)
