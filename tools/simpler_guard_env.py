"""SimplerEnv Google Robot (GR00T N1.6 fractal) pieces for tools/cam_guard20s.py, the v20 rule unchanged on a second
simulator. The rule code is LIBERO's two-camera code; SimplerEnv has one camera (overhead_camera), so every frame is that
image resized to 256x256 and duplicated into both halves of the [256, 512] frame the world model and the rule use, and
every failure hits both halves alike (cam_guard20s.corrupt). The policy sees the left half only.

worker(conn, plan_path): one SAPIEN env per process, protocol of stale_eval.worker:
  ("start", {"task_id": i})  -> reset to plan[i] (official visual-matching setup, condition "none", as tools/simpler_eval.py)
  ("chunk", env actions [n, 7]) -> step them (stop at success), reply the state after the last one
  state = {"frame": [256, 512, 3] uint8, "P": eef_pos (8: xyz + quat wxyz + gripper), "Q", "G": unused, "done": success, "lang"}
GR00TPolicy: GR00T N1.6 servers (gr00t/eval/run_gr00t_server.py, OXE_GOOGLE, sim policy wrapper) behind the calls the rule
makes on rl_vla.Policy: pixel_values / norm_proprio / mean -> policy chunk [B, 8, 7] (gripper in [0, 1], 1 = open) /
unnormalize (identity). GripperPost (GR00T's sticky gripper post-processing) turns a policy chunk into env actions; the
rule keeps those env actions as the commands it feeds the world model (the world model is trained on env actions).
jobs_for(tasks, which): the official grid episodes (which="eval") or a disjoint calibration set (which="cal": pick_coke_can
object positions at the midpoints between the official 5x5 grid points, so no calibration episode is an eval episode)."""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np

V = __import__("os").environ["VLA_HOME"]; sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools")
import simpler_eval as SE  # noqa: E402  (plan helpers, env builder, GripperPost, policy_obs; no simulator import at module level)

_LAST = [None]
CFG = json.load(open(SE.DEFAULT_CONFIG)); HORIZON = int(CFG["protocol"]["gr00t_max_steps"])


def jobs_for(tasks, which="eval", out=None):
    cfg = json.loads(json.dumps(CFG))
    if which == "cal":
        tc = cfg["tasks"]["pick_coke_can"]; (x0, x1, n), (y0, y1, m) = tc["obj_init_x"], tc["obj_init_y"]
        dx, dy = (x1 - x0) / (n - 1), (y1 - y0) / (m - 1)
        tc["obj_init_x"] = [x0 + dx / 2, x1 - dx / 2, n - 1]; tc["obj_init_y"] = [y0 + dy / 2, y1 - dy / 2, m - 1]; tasks = ["pick_coke_can"]
    if which == "calall":  # calibration over every evaluated task: pick_coke_can as "cal", plus move_near's 60 configurations
        # with the robot base moved +0.03 m in x from the official pose (no eval episode has that pose)
        c1 = jobs_for(None, "cal"); p1 = _LAST[0]; p2 = SE.build_plan(cfg, ["move_near"], ["none"])
        for sp in p2:
            sp["robot_init_xy"] = [sp["robot_init_xy"][0] + 0.03, sp["robot_init_xy"][1]]; sp["key"] = "cal_" + sp["key"]
        plan = p1 + p2
    else:
        plan = SE.build_plan(cfg, tasks, ["none"])
    _LAST[0] = plan
    if out:
        json.dump({"cfg": cfg, "plan": plan}, open(out, "w"))
    return [dict(task_id=i, episode=i, lang=None, key=s["key"]) for i, s in enumerate(plan)]


def worker(conn, plan_path):
    os.environ.setdefault("MUJOCO_GL", "egl"); sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools")
    import cv2
    import simpler_eef_pos_patch  # noqa: F401  (obs["agent"]["eef_pos"], before any env is built)
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    d = json.load(open(plan_path)); cfg, plan = d["cfg"], d["plan"]; env = sig = uw = obs = None; instr = ""

    def state(done=False):
        img = cv2.resize(get_image_from_maniskill2_obs_dict(uw, obs), (256, 256), interpolation=cv2.INTER_AREA)
        P = np.asarray(obs["agent"]["eef_pos"], np.float64).copy()
        return {"frame": np.concatenate([img, img], 1), "P": P, "Q": np.array([0.0, 0.0, 0.0, 1.0]), "G": np.zeros(2), "done": done, "lang": instr}

    while True:
        cmd, msg = conn.recv()
        if cmd == "close": break
        if cmd == "start":
            spec = plan[msg["task_id"]]; s2 = SE.env_signature(spec, "default")
            if s2 != sig:
                if env is not None: env.close()
                env = SE.make_env(spec, cfg["protocol"], "default", HORIZON); sig = s2; uw = env.unwrapped
            p, q = SE.camera_local_pose(cfg, spec["condition_params"]); cam = uw._camera_cfgs["overhead_camera"]; cam.p, cam.q = list(p), list(q)
            rio = {"init_xy": np.array(spec["robot_init_xy"]), "init_rot_quat": np.array(spec["robot_init_quat"])}
            obs, _ = env.reset(seed=spec["seed"], options={"robot_init_options": rio, "obj_init_options": json.loads(json.dumps(spec["obj_init"])), "reconfigure": True})
            instr = uw.get_language_instruction(); conn.send(state())
        elif cmd == "chunk":
            done = False
            for a in np.asarray(msg, np.float64):
                obs, _, terminated, truncated, _ = env.step(a)
                if terminated: done = True; break
                if truncated: break
            conn.send(state(done))


class GR00TPolicy:
    def __init__(self, ports, host="127.0.0.1"):
        from gr00t.policy.server_client import PolicyClient
        self.cl = [PolicyClient(host=host, port=int(p)) for p in ports]; self.ex = ThreadPoolExecutor(len(self.cl)); self.T, self.A = 8, 7

    def pixel_values(self, full, wrist, lang=None):
        import torch
        return torch.from_numpy(np.asarray(full, np.uint8)[None])

    def norm_proprio(self, state):
        return np.asarray(state, np.float64)

    def mean(self, lang, pv, proprio):
        import torch
        pv = pv.numpy() if hasattr(pv, "numpy") else np.asarray(pv); n = len(self.cl); out = [None] * len(pv)

        def run(s):
            for i in range(s, len(pv), n):
                act, _ = self.cl[s].get_action(SE.policy_obs(pv[i, 0], proprio[i], lang))
                out[i] = np.stack([np.asarray(act["action." + k], np.float64).reshape(-1)[:8] for k in SE.ACTION_KEYS], -1)
        list(self.ex.map(run, range(n)))
        return torch.from_numpy(np.stack(out).astype(np.float32))

    def unnormalize(self, a):
        return np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a, np.float64)


def env_cmds(b, chunk, n):
    """policy chunk [8, 7] -> env actions [8, 7] through this episode's sticky gripper post-processing (rows past n, which
    are never executed, repeat the last executed one so the post-processor state is not advanced by them)"""
    gp = b.setdefault("gp", SE.GripperPost()); out = np.array(chunk, np.float64)
    for r in range(len(out)):
        out[r, 6] = gp(chunk[r, 6]) if r < n else out[max(0, n - 1), 6]
    return out
