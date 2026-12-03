"""
State correction: bring the end effector into the training-demo start region before the policy acts.

The official LIBERO episode begins with `num_steps_wait` (10) idle steps (dummy action, no policy). During exactly those
steps, if the eef start pose lies outside the region the training demonstrations start from, the dummy action is
replaced by a command toward the eef pose the arm would have at the demos' mean start joint configuration (computed
with the robot's own kinematic model in the current scene, so it does not depend on where the robot is mounted),
spread over the remaining idle steps using the demo-measured per-step realization of a command. "Outside" = the start
joints deviate from the demo mean by more than the 99th percentile over the demos. No extra steps, no policy calls.
All numbers from the training demos:
    fit: python state_correction.py fit --dataset libero_spatial_no_noops --out ../evals/calibration/state_spatial.json
         several datasets (same robot/controller): --dataset libero_spatial_no_noops,libero_object_no_noops,... 

In-place modes (no move to a fixed pose; the arm acts from where it is):
  mode "inplace_ood": keep the end effector inside the region the training demos visit before their first grasp
    (the "pre-grasp tube": eef poses of all demo steps before the first gripper-close command, of the demos with the
    same instruction, or of all demos with tube_scope "all"). Every step of that phase, only the part of the eef offset
    that lies OUTSIDE the tube is pulled back toward the nearest tube state, at most as fast as the demos ever move;
    inside the tube (radius = 99th percentile of the demos' own leave-one-episode-out distance to the other demos'
    tubes) nothing is added, and the policy's command is passed through. The rule stops at the first close command.
    active_from = first step the rule acts (0: also during the idle wait steps; 10: policy steps only).
    Orientation: the part of the angle to that nearest tube state beyond the orientation band is rotated back the same
    way; band "local" (default in the fitted configs) = 99th percentile of the demos' own leave-one-out angle among the
    tube states within the position radius (about 3 deg near the start, about 17 deg near the object).
  mode "nullspace": the OSC controller's nullspace posture target is set to the demos' mean start joints (the posture
    the controller held in the training demos) instead of the perturbed start joints; the eef is not commanded.
  All numbers from the training demos:
    fit: python state_correction.py fit_tube --dataset libero_spatial_no_noops \
             --base ../evals/calibration/state_libero_spatial.json --out ../evals/calibration/state_libero_spatial
"""

import json
import sys

import numpy as np


def wrap(env, cal, n_wait=10):
    """mode "home" (default): move to the demo start pose during the idle steps.
    mode "blend": leave the idle steps alone; the policy starts at once, and the start offset (demo start pose minus
    actual start pose, measured once) is added to the policy's commands in equal parts over the first
    cal["blend_steps"] policy steps, so the trajectory converges onto the one started from the demo pose.
    mode "inplace_ood" / "nullspace": see the module docstring (in-place modes)."""
    from robosuite.utils.transform_utils import quat2mat
    from scipy.spatial.transform import Rotation as Rot
    import mujoco
    q_ref = np.asarray(cal["q_mean"])
    st = {"t": 10 ** 9, "obs": None, "moved": 0, "target": None}

    def target_pose():
        inner = env.env; sim = inner.sim; robot = inner.robots[0]
        m = sim.model._model; d = mujoco.MjData(m)
        d.qpos[:] = sim.data.qpos; d.qpos[robot._ref_joint_pos_indexes] = q_ref
        mujoco.mj_kinematics(m, d)
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
        R = Rot.from_quat(np.r_[d.xquat[body][1:], d.xquat[body][0]])
        return d.site_xpos[site].copy(), R
    set_init, step = env.set_init_state, env.step

    def set_init_state(*a, **k):
        obs = set_init(*a, **k)
        q = env.env.sim.data.qpos[env.env.robots[0]._ref_joint_pos_indexes]
        outside = np.abs(q - q_ref).max() > cal["q_thresh"]
        st.update(t=0, obs=obs, moved=0, target=target_pose() if outside else None, dp0=None, dr0=None)
        return obs

    blend = cal.get("mode", "home") == "blend"
    K = int(cal.get("blend_steps", 16))
    if cal.get("mode") in ("inplace_ood", "nullspace"):
        return _wrap_inplace(env, cal, st, set_init, step, n_wait)

    def corrected_step(action):
        a = np.array(action, dtype=np.float64)
        if blend:
            if st["target"] is not None and st["t"] == n_wait:   # first policy step: measure the start offset once
                o = st["obs"]; p_ref, R_ref = st["target"]
                st["dp0"] = p_ref - o["robot0_eef_pos"]
                st["dr0"] = (R_ref * Rot.from_matrix(quat2mat(o["robot0_eef_quat"])).inv()).as_rotvec()
            if st.get("dp0") is not None and n_wait <= st["t"] < n_wait + K:
                a[:3] = np.clip(a[:3] + st["dp0"] / K / (cal["gain_T"] * 0.05), -1, 1)
                a[3:6] = np.clip(a[3:6] + st["dr0"] / K / (cal["gain_R"] * 0.5), -1, 1)
                st["moved"] += 1
            st["t"] += 1
            out = step(a.tolist())
            st["obs"] = out[0]
            return out
        if st["t"] < n_wait and st["target"] is not None:
            o = st["obs"]; p_ref, R_ref = st["target"]
            dp = p_ref - o["robot0_eef_pos"]
            dr = (R_ref * Rot.from_matrix(quat2mat(o["robot0_eef_quat"])).inv()).as_rotvec()
            if True:
                left = n_wait - st["t"]
                a[:3] = np.clip(dp / left / (cal["gain_T"] * 0.05), -1, 1)
                a[3:6] = np.clip(dr / left / (cal["gain_R"] * 0.5), -1, 1)
                st["moved"] += 1
        st["t"] += 1
        out = step(a.tolist())
        st["obs"] = out[0]
        return out

    env.set_init_state, env.step = set_init_state, corrected_step
    return env, st


def _tube_key(env):
    """instruction key of the current task: the bddl file name (LIBERO-Plus variants load the base task's bddl)."""
    import os
    inner = getattr(env, "env", env)
    name = os.path.basename(getattr(inner, "bddl_file_name", "") or "")
    return name[:-5] if name.endswith(".bddl") else name


def _wrap_inplace(env, cal, st, set_init, step, n_wait):
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Rot
    from robosuite.utils.transform_utils import quat2mat
    q_ref = np.asarray(cal["q_mean"])
    inplace = cal["mode"] == "inplace_ood"
    posture = cal["mode"] == "nullspace" or cal.get("posture_target") == "demo_mean"
    if inplace:
        z = np.load(cal["tube_file"])
        pos, quat, lid, langs = z["pos"], z["quat"], z["lang_id"], [str(x) for x in z["langs"]]
        keys = [l.replace(" ", "_") for l in langs]
        scope = cal.get("tube_scope", "task")
        regions = {"all": (cKDTree(pos), np.arange(len(pos)))}
        r_pos, r_rot = cal["tube"]["all"]["r_pos"], cal["tube"]["all"]["r_rot"]
        v_pos, v_rot = cal["tube"]["v_pos"], cal["tube"]["v_rot"]
        a_from = int(cal.get("active_from", 0))
        use_rot = bool(cal.get("tube_rot", True))
        local = cal.get("tube_rot_band", "global") == "local"
        band = {"task": z["band_task"], "all": z["band_all"]} if local else None
    st.update(region=None, closed=False, scope_used=None, tube_d0=None)

    def set_init_state(*a, **k):
        obs = set_init(*a, **k)
        robot = env.env.robots[0]
        st.update(t=0, obs=obs, moved=0, target=None, closed=False, tube_d0=None)
        if posture:   # nullspace posture target = the demos' mean start joints (as in the training demos)
            robot.controller.initial_joint = q_ref.copy()
        if inplace:
            key = _tube_key(env); hit = [i for i, k_ in enumerate(keys) if key.endswith(k_)] if scope == "task" else []
            if len(hit) == 1:
                if hit[0] not in regions:
                    ids = np.where(lid == hit[0])[0]; regions[hit[0]] = (cKDTree(pos[ids]), ids)
                st["region"], st["scope_used"] = regions[hit[0]], "task"
                st["radii"] = (cal["tube"]["task"]["r_pos"], cal["tube"]["task"]["r_rot"])
            else:
                st["region"], st["scope_used"] = regions["all"], "all"
                st["radii"] = (r_pos, r_rot)
            st["band"] = band[st["scope_used"]] if local else None
        return obs

    def corrected_step(action):
        a = np.array(action, dtype=np.float64)
        if inplace and st["t"] >= n_wait and a[6] > 0:
            st["closed"] = True                     # first close command: the pre-grasp phase is over
        if inplace and st["t"] >= a_from and not st["closed"]:
            o = st["obs"]; p = o["robot0_eef_pos"]; R = Rot.from_matrix(quat2mat(o["robot0_eef_quat"]))
            tree, ids = st["region"]; rp, rr = st["radii"]
            d, j = tree.query(p); j = ids[j]
            if st["tube_d0"] is None:
                st["tube_d0"] = float(d)
            hit = False
            if d > rp:                               # only the part outside the tube, at most the demos' top speed
                e = (pos[j] - p) * (1 - rp / d)
                e = e * min(1.0, v_pos / np.linalg.norm(e))
                a[:3] = np.clip(a[:3] + e / (cal["gain_T"] * 0.05), -1, 1); hit = True
            if use_rot:
                er = (Rot.from_quat(quat[j]) * R.inv()).as_rotvec(); ang = np.linalg.norm(er)
                if st["band"] is not None:
                    rr = st["band"][j]
                if ang > rr:
                    e = er * (1 - rr / ang)
                    e = e * min(1.0, v_rot / np.linalg.norm(e))
                    a[3:6] = np.clip(a[3:6] + e / (cal["gain_R"] * 0.5), -1, 1); hit = True
            st["moved"] += int(hit)
        st["t"] += 1
        out = step(a.tolist())
        st["obs"] = out[0]
        return out

    env.set_init_state, env.step = set_init_state, corrected_step
    return env, st


def fit_tube(dataset, base, out):
    """Pre-grasp tube of the training demos (eef pose of every step before the first gripper-close command), the
    tube radii (99th percentile of each demo step's distance to the nearest step of the OTHER demos' tubes, same
    instruction / all demos; orientation: angle to that nearest step) and the speed caps (99th percentile of the demos'
    per-step eef translation / rotation). Gains and q_mean are copied from the base calibration (same demos).
    Writes <out>_tube.npz and the configs <out>_inplace_task.json, <out>_inplace_task_act.json,
    <out>_inplace_all.json, <out>_nullspace.json (all with open(..., "x"): never overwrites)."""
    import os
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from robosuite.utils.transform_utils import axisangle2quat
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Rot
    tf.config.set_visible_devices([], "GPU")
    names = dataset.split(",")
    P, Q, E, L, langs, dT, dR = [], [], [], [], [], [], []
    ep = 0
    for name in names:
        root = os.path.join(os.environ["VLA_HOME"], "VLA-Adapter/data/libero", name, "1.0.0")
        for e in tfds.builder_from_directory(root).as_dataset(split="train"):
            st = list(e["steps"].as_numpy_iterator())
            s = np.stack([x["observation"]["state"] for x in st]); a = np.stack([x["action"] for x in st])
            lang = st[0]["language_instruction"].decode()
            if lang not in langs:
                langs.append(lang)
            R = Rot.from_quat([axisangle2quat(x[3:6]) for x in s])
            dT.append(np.linalg.norm(s[1:, :3] - s[:-1, :3], axis=1)); dR.append((R[1:] * R[:-1].inv()).magnitude())
            c = np.where(a[:, 6] > 0)[0]; k = c[0] if len(c) else len(s)
            P.append(s[:k, :3]); Q.append(R[:k].as_quat()); E.append(np.full(k, ep)); L.append(np.full(k, langs.index(lang)))
            ep += 1
    P, Q, E, L = map(np.concatenate, (P, Q, E, L)); Rq = Rot.from_quat(Q)

    def loo(mask_of, same):
        """per tube state: distance / angle to the position-nearest state of the other demos (same scope); radii =
        99th percentiles; local orientation band of a state = 99th percentile of those angles over the tube states
        within the position radius (orientation varies little near the start, more near the object)."""
        dp, da = np.zeros(len(P)), np.zeros(len(P))
        for e in np.unique(E):
            me = E == e; oth = mask_of(e) & ~me
            ids = np.where(oth)[0]; d, j = cKDTree(P[ids]).query(P[me])
            dp[me] = d; da[me] = (Rq[ids[j]] * Rq[np.where(me)[0]].inv()).magnitude()
        r_pos = float(np.percentile(dp, 99)); tree = cKDTree(P); band = np.zeros(len(P))
        for i in range(len(P)):
            nb = np.asarray(tree.query_ball_point(P[i], r_pos)); nb = nb[same(nb, i)]
            band[i] = np.percentile(da[nb], 99)
        return {"r_pos": r_pos, "r_rot": float(np.percentile(da, 99)), "loo_pos_p50": float(np.median(dp)),
                "loo_rot_p50": float(np.median(da)), "band_p10_p50_p90": np.percentile(band, [10, 50, 90]).tolist()}, band
    ep_lang = {e: L[E == e][0] for e in np.unique(E)}
    t_task, band_task = loo(lambda e: L == ep_lang[e], lambda nb, i: L[nb] == L[i])
    t_all, band_all = loo(lambda e: np.ones(len(E), bool), lambda nb, i: np.ones(len(nb), bool))
    tube = {"task": t_task, "all": t_all,
            "v_pos": float(np.percentile(np.concatenate(dT), 99)), "v_rot": float(np.percentile(np.concatenate(dR), 99)),
            "n_states": int(len(P)), "n_episodes": int(ep), "n_instructions": len(langs)}
    b = json.load(open(base))["state"]
    with open(out + "_tube.npz", "xb") as f:
        np.savez(f, pos=P, quat=Q, lang_id=L, episode=E, langs=np.array(langs), band_task=band_task, band_all=band_all)
    src = (f"training demonstrations of {', '.join(names)} only (pre-grasp eef poses, leave-one-episode-out radii, "
           f"per-step speed caps; gains/q_mean from {os.path.basename(base)}); no evaluation rollouts")
    common = {k: b[k] for k in ("q_mean", "q_thresh", "gain_T", "gain_R", "n_episodes")}
    for suffix, extra in [("_inplace_task", {"mode": "inplace_ood", "tube_scope": "task", "active_from": 0}),
                          ("_inplace_task_act", {"mode": "inplace_ood", "tube_scope": "task", "active_from": 10}),
                          ("_inplace_all", {"mode": "inplace_ood", "tube_scope": "all", "active_from": 0}),
                          ("_nullspace", {"mode": "nullspace"})]:
        cfg = dict(common, **extra)
        if extra["mode"] == "inplace_ood":
            cfg.update(tube_file=os.path.abspath(out + "_tube.npz"), tube=tube, tube_rot=True, tube_rot_band="local")
        with open(out + suffix + ".json", "x") as f:
            json.dump({"source": src, "state": cfg}, f, indent=1)
    print(json.dumps(tube, indent=1))


def fit(dataset, out):
    """dataset: one RLDS name or several, comma-separated (same robot and controller). With several, the start-joint
    region and the realization gains are taken over the union of all demos, and per-dataset diagnostics are added
    (own mean start joints, their distance to the pooled mean, share of each dataset's starts the pooled rule calls
    outside). With one dataset the computation is the original single-suite fit."""
    import os
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from robosuite.utils.transform_utils import axisangle2quat
    from scipy.spatial.transform import Rotation as Rot
    tf.config.set_visible_devices([], "GPU")
    names = dataset.split(",")
    j0, xs, ysT, ysR, owner = [], [], [], [], []
    for name in names:
        root = os.path.join(os.environ["VLA_HOME"], "VLA-Adapter/data/libero", name, "1.0.0")
        for ep in tfds.builder_from_directory(root).as_dataset(split="train"):
            st = list(ep["steps"].as_numpy_iterator())
            s = np.stack([x["observation"]["state"] for x in st]); a = np.stack([x["action"] for x in st])
            R = Rot.from_quat([axisangle2quat(x[3:6]) for x in s])
            j0.append(np.stack([x["observation"]["joint_state"] for x in st])[0]); owner.append(name)
            xs.append(a[:-1, :6]); ysT.append(s[1:, :3] - s[:-1, :3]); ysR.append((R[1:] * R[:-1].inv()).as_rotvec())
    j0 = np.asarray(j0); q_mean = j0.mean(0); owner = np.asarray(owner)
    x = np.concatenate(xs); yT = np.concatenate(ysT); yR = np.concatenate(ysR)
    cT, cR = 0.05 * x[:, :3], 0.5 * x[:, 3:6]
    cal = {"q_mean": q_mean.tolist(), "q_thresh": float(np.percentile(np.abs(j0 - q_mean).max(1), 99)),
           "gain_T": float((cT * yT).sum() / (cT * cT).sum()), "gain_R": float((cR * yR).sum() / (cR * cR).sum()),
           "n_episodes": int(len(j0))}
    if len(names) > 1:
        cal["per_dataset"] = {}
        for name in names:
            jd = j0[owner == name]; md = jd.mean(0); dev = np.abs(jd - q_mean).max(1)
            cal["per_dataset"][name] = {
                "n_episodes": int(len(jd)), "q_mean": md.tolist(),
                "q_mean_minus_pooled_maxabs": float(np.abs(md - q_mean).max()),
                "own_q_thresh": float(np.percentile(np.abs(jd - md).max(1), 99)),
                "p99_dev_from_pooled_mean": float(np.percentile(dev, 99)),
                "share_outside_pooled_thresh": float((dev > cal["q_thresh"]).mean())}
    with open(out, "x") as f:
        json.dump({"source": f"training demonstrations of {', '.join(names)} only (start states and per-step realization); "
                             f"no evaluation rollouts", "state": cal}, f, indent=1)
    print(json.dumps(cal, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fit_tube":
        import argparse
        p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--dataset"); p.add_argument("--base")
        p.add_argument("--out", help="prefix, e.g. ../evals/calibration/state_libero_spatial")
        a = p.parse_args(); fit_tube(a.dataset, a.base, a.out)
    if sys.argv[1] == "fit":
        import argparse
        p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--dataset", help="one or several (comma-separated)")
        p.add_argument("--out")
        a = p.parse_args(); fit(a.dataset, a.out)
