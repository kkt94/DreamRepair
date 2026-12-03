"""stale_eval.worker + one extra message for the 'unexpected state change' test: ("pushchunk", (cmds, dist, seed)) first moves the
first free-jointed object of interest by `dist` metres in a seeded random horizontal direction (cameras untouched), then executes the
chunk and replies once, exactly like ("chunk", cmds). Everything else is identical to tools/stale_eval.py:worker."""
import os, sys
import numpy as np
W = __import__("os").environ["DREAMREPAIR_HOME"]; V = __import__("os").environ["VLA_HOME"]; sys.path.insert(0, f"{W}/tools"); sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools")
import rii_fast
from rii_core import N_IDLE


def push(env, dist, seed):
    e = env.env; sim = e.sim; names = list(getattr(e, "obj_of_interest", [])) + [n for n in e.objects_dict if n not in getattr(e, "obj_of_interest", [])]
    for n in names:
        o = e.objects_dict.get(n)
        if o is None or not o.joints: continue
        j = o.joints[0]
        try: q = np.array(sim.data.get_joint_qpos(j), float)
        except Exception: continue
        if q.shape != (7,): continue
        th = np.random.default_rng(seed).uniform(0, 2 * np.pi); q[0] += dist * np.cos(th); q[1] += dist * np.sin(th)
        sim.data.set_joint_qpos(j, q); sim.data.set_joint_qvel(j, np.zeros(6)); sim.forward(); return n
    return None


def worker(conn, suite):
    os.environ.setdefault("MUJOCO_GL", "egl"); sys.path.insert(0, f"{V}/VLA-Adapter"); sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools")
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action
    from experiments.robot.libero.run_libero_eval import prepare_observation
    S = benchmark.get_benchmark_dict()[suite](); env = cur = init = None; dummy = get_libero_dummy_action("openvla")

    def state(obs, done=False):
        o, _ = prepare_observation(obs, 256); P = np.asarray(obs["robot0_eef_pos"]).copy(); Q = np.asarray(obs["robot0_eef_quat"]).copy(); G = np.asarray(obs["robot0_gripper_qpos"], float).copy()
        return {"frame": np.concatenate([o["full_image"], o["wrist_image"]], 1), "P": P, "Q": Q, "G": G, "done": done}

    while True:
        cmd, msg = conn.recv()
        if cmd == "close": break
        if cmd == "start":
            if msg["task_id"] != cur:
                if env is not None: env.close()
                env, _ = get_libero_env(S.get_task(msg["task_id"]), "openvla", resolution=256); cur = msg["task_id"]; init = S.get_task_init_states(cur)
            rii_fast.cameras(env.env, True); env.reset(); env.set_init_state(init[msg["episode"]]); obs, _ = rii_fast.steps(env, [dummy] * N_IDLE); conn.send(state(obs))
        elif cmd == "chunk":
            obs, done = rii_fast.steps(env, msg.tolist()); conn.send(state(obs, bool(done)))
        elif cmd == "pushchunk":
            c, dist, seed = msg; nm = push(env, dist, seed); print(f"PUSHED {nm}", flush=True)
            obs, done = rii_fast.steps(env, c.tolist()); conn.send(state(obs, bool(done)))
