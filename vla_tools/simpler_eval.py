"""
SimplerEnv Google Robot evaluation harness for GR00T N1.6 fractal (policy server) with our runtime plug-ins.

Scenes are the variant-aggregation (VA) scenes with NO real-image overlay (rgb_overlay_path=None), so a moved camera
sees a physically consistent scene (the visual-matching overlay is a fixed real photo; SIMPLER_SETUP.md 4.1). Episodes
are the official VA base-setup grids (tools/simpler_eval_grid.json, from SimplerEnv scripts/rt1_*_variant_agg.sh),
each reset with one explicit seed and reconfigure=True, so an episode is identical across runs (alone / package) and
does not depend on which worker ran what before it. Conditions (camera pose, head joints, arm-joint noise) are applied
identically whatever plug-ins are on.

  dry run (CPU, no env, no policy): prints every (condition, episode) of the plan and the counts
    python tools/simpler_eval.py --dry_run --preset core
  smoke test (GPU): 2 grid episodes per task variant and condition, first input frames saved
    python $VLA_ROOT/tools/simpler_eval.py --out_dir $VLA_ROOT/evals/simpler/smoke --preset smoke --limit 2 --save_first_frame --log_state
  run (GPU: SAPIEN renderer per worker + a GR00T server started separately, SIMPLER_SETUP.md 5):
    source activate_simpler.sh
    python $VLA_ROOT/tools/simpler_eval.py --out_dir $VLA_ROOT/evals/simpler/alone_core --preset core \
        --workers 4 --policy_host 127.0.0.1 --policy_port 5555 [--log_state]
    ... --correction $VLA_ROOT/evals/calibration/simpler_fractal_relres2_w1.json      (execution correction)
    ... --view_synth identity                                                          (placeholder hook)

Output (out_dir): run_config.json (settings; a resumed run must match it), shards/episodes.w<k>.jsonl (one line per
finished episode, appended by worker k), episodes.jsonl (all shards merged in plan order when the run ends; rebuilt on
every resume). Finished episode keys are skipped on resume. Worker k runs plan entries i with i % workers == k.
Untested on GPU (written without rendering): see SIMPLER_PORT.md for the GPU steps still needed.
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "simpler_eval_grid.json")
ACTION_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
STATE_KEYS = ("x", "y", "z", "rx", "ry", "rz", "rw", "gripper")
LANG_KEY = "annotation.human.action.task_description"


# ------------------------------------------------------------------------------------------------------------------ #
# plan (CPU only, no simulator import)
# ------------------------------------------------------------------------------------------------------------------ #
def linspace3(t):
    return np.linspace(t[0], t[1], int(t[2]))


def quat_mul(a, b):
    """Hamilton product, wxyz (sapien.Pose(q=a) * sapien.Pose(q=b))"""
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rotm_to_wxyz(R):
    from scipy.spatial.transform import Rotation as Rot
    x, y, z, w = Rot.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def euler_sxyz_wxyz(r, p, y):
    """transforms3d.euler.euler2quat(r, p, y) (static axes x, y, z), as simpler_env/evaluation/argparse.py uses"""
    from scipy.spatial.transform import Rotation as Rot
    x_, y_, z_, w_ = Rot.from_euler("xyz", [r, p, y]).as_quat()
    return np.array([w_, x_, y_, z_])


def robot_quats(rpy9, center):
    """simpler_env/evaluation/argparse.py: (Pose(q=euler2quat(r, p, y)) * Pose(q=center)).q for the r / p / y grids"""
    out = []
    for r in linspace3(rpy9[:3]):
        for p in linspace3(rpy9[3:6]):
            for y in linspace3(rpy9[6:]):
                out.append(quat_mul(euler_sxyz_wxyz(r, p, y), np.asarray(center, dtype=np.float64)))
    return out


def official_episode_seed():
    """seed the official evaluator's env.reset(seed=None) draws on a freshly built ManiSkill env (set_main_rng(2022))"""
    return int(np.random.RandomState(2022).randint(2 ** 32))


def base_episodes(cfg, tasks=None):
    """official VA base-setup grids, in the official loop order (maniskill2_evaluator.py: robot x, y, quat, then object)"""
    seed = official_episode_seed() if cfg["protocol"]["episode_seed"] == "official" else int(cfg["protocol"]["episode_seed"])
    eps = []
    for task, tc in cfg["tasks"].items():
        if tasks and task not in tasks:
            continue
        for var, vc in tc["variants"].items():
            idx = 0
            for rx in linspace3(tc["robot_init_x"]):
                for ry in linspace3(tc["robot_init_y"]):
                    for rq in robot_quats(tc["robot_init_rot_rpy"], tc["robot_init_rot_quat_center"]):
                        if tc["obj_variation"] == "xy":
                            objs = [{"init_xy": [float(ox), float(oy)]} for ox in linspace3(tc["obj_init_x"]) for oy in linspace3(tc["obj_init_y"])]
                        else:
                            objs = [{"episode_id": int(e)} for e in range(*tc["obj_episode_range"])]
                        for obj in objs:
                            eps.append({"task": task, "variant": var, "episode_id": f"{task}:{var}:{idx:03d}",
                                        "env_name": vc["env_name"], "scene_name": tc["scene_name"],
                                        "build_kwargs": dict(vc["build_kwargs"]),
                                        "robot_init_xy": [float(rx), float(ry)], "robot_init_quat": [float(v) for v in rq],
                                        "obj_init": obj, "seed": seed, "official_max_steps": int(tc["official_max_steps"])})
                            idx += 1
    return eps


def select_conditions(cfg, preset=None, names=None):
    if names:
        sel = names
    elif preset:
        sel = cfg["presets"][preset]
    else:
        sel = ["none"]
    for n in sel:
        assert n in cfg["conditions"], f"unknown condition {n!r}"
    return sel


def camera_local_pose(cfg, cond):
    """mounted-camera local pose (p, q wxyz) in link_camera (OpenCV axes) for a camera condition"""
    from scipy.spatial.transform import Rotation as Rot
    q0 = np.asarray(cfg["camera_q0_wxyz"], dtype=np.float64)
    if cond["type"] != "camera":
        return [0.0, 0.0, 0.0], q0.tolist()
    d = {k: np.deg2rad(v) for k, v in cond.get("rot_deg", {}).items()}
    Rd = (Rot.from_rotvec([0, d.get("pan", 0.0), 0]) * Rot.from_rotvec([d.get("tilt", 0.0), 0, 0])
          * Rot.from_rotvec([0, 0, d.get("roll", 0.0)])).as_matrix()
    q = quat_mul(rotm_to_wxyz(Rd), q0)
    return [float(v) for v in cond.get("trans_m", [0, 0, 0])], [float(v) for v in q]


def build_plan(cfg, tasks, conds):
    eps = base_episodes(cfg, tasks)
    plan = []
    for c in conds:
        cc = cfg["conditions"][c]
        for e in eps:
            spec = dict(copy.deepcopy(e), condition=c, condition_params=cc, key=f"{c}|{e['episode_id']}")
            spec["joint_noise_seed"] = int((cfg["protocol"]["joint_noise_seed_base"] ^ zlib.crc32(e["episode_id"].encode())) & 0xFFFFFFFF)
            plan.append(spec)
    return plan


def env_signature(spec, drawer_shader):
    bk = dict(spec["build_kwargs"])
    if drawer_shader == "default":
        bk.pop("shader_dir", None)
    return spec["env_name"], spec["scene_name"], json.dumps(bk, sort_keys=True)


# ------------------------------------------------------------------------------------------------------------------ #
# output helpers
# ------------------------------------------------------------------------------------------------------------------ #
def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def r5(a):
    return [round(float(v), 5) for v in np.asarray(a).ravel()]


def finished_keys(out_dir):
    keys = set()
    paths = [os.path.join(out_dir, "episodes.jsonl")]
    sd = os.path.join(out_dir, "shards")
    if os.path.isdir(sd):
        paths += [os.path.join(sd, f) for f in sorted(os.listdir(sd)) if f.endswith(".jsonl")]
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    keys.add(json.loads(line)["key"])
                except (json.JSONDecodeError, KeyError):
                    pass   # a line cut by a crash: that episode is rerun
    return keys


def merge(out_dir, plan):
    recs = {}
    paths = [os.path.join(out_dir, "episodes.jsonl")]
    sd = os.path.join(out_dir, "shards")
    if os.path.isdir(sd):
        paths += [os.path.join(sd, f) for f in sorted(os.listdir(sd)) if f.endswith(".jsonl")]
    for p in paths:
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        recs.setdefault(r["key"], line.rstrip("\n"))
                    except (json.JSONDecodeError, KeyError):
                        pass
    order = {s["key"]: i for i, s in enumerate(plan)}
    keys = sorted(recs, key=lambda k: (order.get(k, len(order)), k))
    tmp = os.path.join(out_dir, "episodes.jsonl.tmp")
    with open(tmp, "w") as f:
        for k in keys:
            f.write(recs[k] + "\n")
    os.replace(tmp, os.path.join(out_dir, "episodes.jsonl"))
    return len(keys)


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------------------ #
# rollout (GPU side: simulator + policy client)
# ------------------------------------------------------------------------------------------------------------------ #
class GripperPost:
    """GR00T's GoogleFractalEnv._postprocess_gripper (gr00t/eval/sim/SimplerEnv/simpler_env.py): policy gripper in
    [0, 1] (1 = open) -> SimplerEnv relative command, sticky for 15 steps"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.on, self.value, self.repeat, self.n = False, 0.0, 0, 15

    def __call__(self, g):
        rel = -((float(g) * 2) - 1)
        if abs(rel) > 0.5 and not self.on:
            self.on, self.value = True, rel
        if self.on:
            self.repeat += 1
            rel = self.value
        if self.repeat == self.n:
            self.on, self.repeat, self.value = False, 0, 0.0
        return rel


def view_synth_hook(mode):
    """placeholder for the view-synthesis plug-in (port pending): 'identity' passes the image through (plumbing test)"""
    if mode is None:
        return None
    if mode == "identity":
        return lambda img, ctx: img
    raise NotImplementedError(f"--view_synth {mode!r}: the SimplerEnv synthesis port is not implemented yet (see SIMPLER_PORT.md)")


def install_joint_noise(uw):
    """wrap env.unwrapped._initialize_agent (SIMPLER_SETUP.md 4.2): after the scene's own robot initialisation, add
    N(0, sigma^2) to the 7 arm joints with an RNG separate from the scene RNG; parameters in uw._jn = (sigma, seed)"""
    if getattr(uw, "_jn_installed", False):
        return
    cls_init = type(uw)._initialize_agent

    def _initialize_agent():
        cls_init(uw)
        sigma, seed = getattr(uw, "_jn", (0.0, 0))
        uw._jn_applied = None
        if sigma > 0:
            q = uw.agent.robot.get_qpos().copy()
            noise = sigma * np.random.RandomState(seed).standard_normal(7)
            q[:7] += noise
            lo, hi = uw.agent.robot.get_qlimits().T
            uw.agent.reset(np.clip(q, lo, hi))
            uw._jn_applied = noise

    uw._initialize_agent = _initialize_agent
    uw._jn_installed = True


def make_env(spec, proto, drawer_shader, horizon):
    import mani_skill2_real2sim.envs  # noqa: F401
    from simpler_env.utils.env.env_builder import build_maniskill2_env
    _, scene, bk = env_signature(spec, drawer_shader)
    bk = json.loads(bk)
    kwargs = dict(obs_mode=proto["obs_mode"], robot=proto["robot"], sim_freq=proto["sim_freq"], control_mode=proto["control_mode"],
                  control_freq=proto["control_freq"], max_episode_steps=horizon, scene_name=scene,
                  camera_cfgs={"add_segmentation": True}, rgb_overlay_path=None)
    if "shader_dir" in bk:   # maniskill2_evaluator.py puts the ray-tracing key first
        bk = dict(shader_dir=bk.pop("shader_dir"), **bk)
    return build_maniskill2_env(spec["env_name"], **bk, **kwargs)


def policy_obs(img, eef, instr):
    import cv2
    q_xyzw = np.roll(np.asarray(eef[3:7]), -1)
    st = [eef[0], eef[1], eef[2], *q_xyzw, 1.0 - eef[7]]
    obs = {"video.image": cv2.resize(img, (320, 256))[None, None].astype(np.uint8)}
    for k, v in zip(STATE_KEYS, st):
        obs["state." + k] = np.array([[[v]]], dtype=np.float32)
    obs[LANG_KEY] = [instr]
    return obs


def run_episode(env, spec, cfg, args, client, fb, synth, worker):
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    uw = env.unwrapped
    proto = cfg["protocol"]
    cond = spec["condition_params"]
    horizon = proto["gr00t_max_steps"] if args.horizon == "gr00t" else spec["official_max_steps"]
    # camera: local mounted pose (applied by the reconfigure below)
    p, q = camera_local_pose(cfg, cond)
    cam = uw._camera_cfgs["overhead_camera"]
    cam.p, cam.q = list(p), list(q)
    # arm-joint noise (own RNG)
    install_joint_noise(uw)
    uw._jn = (float(cond.get("sigma_rad", 0.0)) if cond["type"] == "joint_noise" else 0.0, spec["joint_noise_seed"])
    rio = {"init_xy": np.array(spec["robot_init_xy"]), "init_rot_quat": np.array(spec["robot_init_quat"])}
    if cond["type"] == "head":
        qpos = np.array(cfg["default_qpos"], dtype=np.float64)
        qpos[9] += cond.get("d_pan", 0.0); qpos[10] += cond.get("d_tilt", 0.0)
        rio["qpos"] = qpos
    options = {"robot_init_options": rio, "obj_init_options": copy.deepcopy(spec["obj_init"]), "reconfigure": True}
    t0 = time.time()
    obs, info = env.reset(seed=spec["seed"], options=options)
    instr = uw.get_language_instruction()
    eef0, q0 = np.asarray(obs["agent"]["eef_pos"], dtype=np.float64), uw.agent.robot.get_qpos().copy()
    grip = GripperPost()
    if fb is not None:
        fb.reset(); fb.update_eef(eef0)
    try:
        client.reset()
    except Exception:
        pass
    log = {"eef": [], "qpos": [], "a_policy": [], "a_cmd": [], "a_env": []} if args.log_state else None
    t, success_any, success_final, t_pol, n_pol, first_success = 0, False, False, 0.0, 0, None
    done = False
    while not done and t < horizon:
        img = get_image_from_maniskill2_obs_dict(uw, obs)
        pobs = policy_obs(img, np.asarray(obs["agent"]["eef_pos"], dtype=np.float64), instr)
        if synth is not None:
            pobs["video.image"][0, 0] = synth(pobs["video.image"][0, 0], {"env": uw, "obs": obs, "step": t, "spec": spec})
        if t == 0 and args.save_first_frame:
            import cv2
            fd = os.path.join(args.out_dir, "frames"); os.makedirs(fd, exist_ok=True)
            cv2.imwrite(os.path.join(fd, spec["key"].replace("|", "__").replace(":", "_") + ".png"),
                        cv2.cvtColor(pobs["video.image"][0, 0], cv2.COLOR_RGB2BGR))
        tp = time.time()
        act, _ = client.get_action(pobs)
        t_pol += time.time() - tp; n_pol += 1
        chunk = np.stack([np.asarray(act["action." + k], dtype=np.float64).reshape(-1)[: args.chunk_len] for k in ACTION_KEYS], -1)
        for j in range(args.n_action_steps):
            a_pol = chunk[j]
            a_cmd = fb.correct(a_pol) if fb is not None else a_pol.copy()
            a_env = np.r_[a_cmd[:6], grip(a_cmd[6])]
            obs, _, terminated, truncated, info = env.step(a_env)
            t += 1
            eef = np.asarray(obs["agent"]["eef_pos"], dtype=np.float64)
            if fb is not None:
                fb.update_eef(eef)
            if log is not None:
                log["eef"].append(r5(eef)); log["qpos"].append(r5(uw.agent.robot.get_qpos()))
                log["a_policy"].append(r5(a_pol)); log["a_cmd"].append(r5(a_cmd)); log["a_env"].append(r5(a_env))
            success_final = bool(terminated)
            if terminated and first_success is None:
                first_success, success_any = t, True
            if (terminated and args.horizon == "gr00t") or truncated or t >= horizon:
                done = True
                break
    rec = {"key": spec["key"], "task": spec["task"], "variant": spec["variant"], "episode_id": spec["episode_id"],
           "condition": spec["condition"], "condition_params": spec["condition_params"],
           "success": success_any if args.horizon == "gr00t" else success_final,
           "success_any": success_any, "first_success_step": first_success, "steps": t, "horizon": horizon,
           "seconds": round(time.time() - t0, 3), "policy_calls": n_pol, "policy_seconds": round(t_pol, 3),
           "instruction": instr, "env_name": spec["env_name"], "build_kwargs": spec["build_kwargs"],
           "robot_init_xy": spec["robot_init_xy"], "robot_init_quat": spec["robot_init_quat"], "obj_init": spec["obj_init"],
           "seed": spec["seed"], "joint_noise_seed": spec["joint_noise_seed"],
           "joint_noise": r5(uw._jn_applied) if getattr(uw, "_jn_applied", None) is not None else None,
           "camera_local_pose": {"p": p, "q": q}, "init_eef": r5(eef0), "init_qpos": r5(q0),
           "episode_stats": jsonable(info.get("episode_stats", {})), "worker": worker,
           "correction": fb.fired if fb is not None else None, "view_synth": args.view_synth}
    if log is not None:
        rec["state"] = log
    return rec


def worker_main(wid, nw, plan, cfg, args):
    sys.path.insert(0, HERE)
    import simpler_eef_pos_patch  # noqa: F401  (obs["agent"]["eef_pos"], before any env is built)
    from gr00t.policy.server_client import PolicyClient
    ports = [int(p) for p in str(args.policy_port).split(",")]
    client = PolicyClient(host=args.policy_host, port=ports[wid % len(ports)])
    fb = None
    if args.correction:
        from simpler_intent import SimplerIntentFeedback
        fb = SimplerIntentFeedback(args.correction)
    synth = view_synth_hook(args.view_synth)
    done = finished_keys(args.out_dir)
    mine = [s for i, s in enumerate(plan) if i % nw == wid and s["key"] not in done]
    shard = os.path.join(args.out_dir, "shards", f"episodes.w{wid}.jsonl")
    groups = {}
    for s in mine:
        groups.setdefault(env_signature(s, args.drawer_shader), []).append(s)
    print(f"[w{wid}] {len(mine)} episodes in {len(groups)} env groups", flush=True)
    for sig, specs in groups.items():
        env = make_env(specs[0], cfg["protocol"], args.drawer_shader, cfg["protocol"]["gr00t_max_steps"]
                       if args.horizon == "gr00t" else specs[0]["official_max_steps"])
        try:
            for s in specs:
                rec = run_episode(env, s, cfg, args, client, fb, synth, wid)
                with open(shard, "a") as f:
                    f.write(json.dumps(jsonable(rec)) + "\n")
                print(f"[w{wid}] {s['key']} success={rec['success']} steps={rec['steps']} {rec['seconds']:.1f}s", flush=True)
        finally:
            env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--preset", default=None, help="condition preset in the config (core / full / smoke)")
    p.add_argument("--conditions", default="", help="comma-separated condition names (overrides --preset)")
    p.add_argument("--tasks", default="", help="comma-separated task names (default: all tasks in the config)")
    p.add_argument("--out_dir", default="")
    p.add_argument("--dry_run", action="store_true", help="print the plan and counts only (CPU, no env, no policy)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--worker_id", type=int, default=None, help="run only this worker inline (manual launching)")
    p.add_argument("--policy_host", default="127.0.0.1")
    p.add_argument("--policy_port", default="5555", help="one port or a comma list (worker k uses port k mod n)")
    p.add_argument("--n_action_steps", type=int, default=1, help="actions executed per policy query (GR00T published: 1)")
    p.add_argument("--chunk_len", type=int, default=8, help="actions returned per GR00T query")
    p.add_argument("--horizon", choices=["gr00t", "official"], default="gr00t")
    p.add_argument("--drawer_shader", choices=["rt", "default"], default="rt", help="rt = official VA drawer setting")
    p.add_argument("--correction", default="", help="simpler_intent calibration json (execution correction)")
    p.add_argument("--allow_window_mismatch", action="store_true")
    p.add_argument("--view_synth", default=None, help="placeholder hook; only 'identity' is implemented")
    p.add_argument("--log_state", action="store_true", help="per-step eef / qpos / actions in episodes.jsonl")
    p.add_argument("--limit", type=int, default=0, help="keep only the first N grid episodes per (condition, task, variant); smoke tests")
    p.add_argument("--save_first_frame", action="store_true", help="save the policy's first input image per episode to out_dir/frames")
    args = p.parse_args()

    cfg = json.loads(open(args.config).read())
    tasks = [t for t in args.tasks.split(",") if t] or None
    conds = select_conditions(cfg, args.preset, [c for c in args.conditions.split(",") if c])
    plan = build_plan(cfg, tasks, conds)
    if args.limit:
        cnt, kept = {}, []
        for s in plan:
            k = (s["condition"], s["task"], s["variant"]); cnt[k] = cnt.get(k, 0) + 1
            if cnt[k] <= args.limit:
                kept.append(s)
        plan = kept
    assert len({s["key"] for s in plan}) == len(plan)
    assert 1 <= args.n_action_steps <= args.chunk_len

    if args.dry_run:
        for i, s in enumerate(plan):
            extra = ""
            if s["condition_params"]["type"] == "camera":
                pp, qq = camera_local_pose(cfg, s["condition_params"])
                extra = f" cam_p={np.round(pp, 3).tolist()} cam_q={np.round(qq, 4).tolist()}"
            print(f"{i:5d} w{i % args.workers} {s['key']:40s} env={s['env_name']} robot_xy={np.round(s['robot_init_xy'], 3).tolist()} "
                  f"obj={s['obj_init']} seed={s['seed']} jn_seed={s['joint_noise_seed']}{extra}")
        by_task = {}
        for s in plan:
            by_task.setdefault(f"{s['task']}:{s['variant']}", set()).add(s["episode_id"])
        n_base = sum(len(v) for v in by_task.values())
        print("\n# base episodes per task/variant:", {k: len(v) for k, v in by_task.items()}, "total", n_base)
        print(f"# conditions ({len(conds)}):", ",".join(conds))
        print(f"# plan: {len(plan)} episodes = {n_base} x {len(conds)}; per worker ~{int(np.ceil(len(plan) / args.workers))}")
        if args.out_dir and os.path.isdir(args.out_dir):
            print(f"# already finished in {args.out_dir}: {len(finished_keys(args.out_dir) & {s['key'] for s in plan})}")
        return

    assert args.out_dir, "--out_dir is required"
    if args.correction:
        cal = json.loads(open(args.correction).read())["feedback"]
        if int(cal["window"]) != args.n_action_steps and not args.allow_window_mismatch:
            raise SystemExit(f"correction window {cal['window']} != --n_action_steps {args.n_action_steps} "
                             "(W must be the executed chunk; use the matching calibration)")
    view_synth_hook(args.view_synth)   # fail early on an unimplemented mode
    os.makedirs(os.path.join(args.out_dir, "shards"), exist_ok=True)
    setting = {"config": os.path.abspath(args.config), "config_sha": file_sha(args.config), "n_action_steps": args.n_action_steps,
               "chunk_len": args.chunk_len, "horizon": args.horizon, "drawer_shader": args.drawer_shader,
               "correction": os.path.abspath(args.correction) if args.correction else None,
               "correction_sha": file_sha(args.correction) if args.correction else None, "view_synth": args.view_synth}
    rc = os.path.join(args.out_dir, "run_config.json")
    if os.path.exists(rc):
        old = json.loads(open(rc).read())["setting"]
        if old != setting:
            raise SystemExit(f"{rc} has different settings (one run dir = one setting):\n old {old}\n new {setting}")
    else:
        with open(rc, "x") as f:
            json.dump({"setting": setting, "argv": sys.argv, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)

    if args.worker_id is not None:
        worker_main(args.worker_id, args.workers, plan, cfg, args)
    elif args.workers == 1:
        worker_main(0, 1, plan, cfg, args)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=worker_main, args=(k, args.workers, plan, cfg, args)) for k in range(args.workers)]
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
        bad = [k for k, pr in enumerate(procs) if pr.exitcode != 0]
        if bad:
            print(f"workers {bad} exited with errors; rerun the same command to resume", flush=True)
    n = merge(args.out_dir, plan)
    keys = {s["key"] for s in plan}
    recs = [json.loads(l) for l in open(os.path.join(args.out_dir, "episodes.jsonl")) if l.strip()]
    recs = [r for r in recs if r["key"] in keys]
    print(f"merged {n} records; this plan: {len(recs)}/{len(plan)} finished")
    by = {}
    for r in recs:
        by.setdefault((r["condition"], r["task"]), []).append(r["success"])
    for (c, t), v in sorted(by.items()):
        print(f"  {c:18s} {t:14s} {100 * np.mean(v):5.1f}% ({sum(v)}/{len(v)})")


if __name__ == "__main__":
    main()
