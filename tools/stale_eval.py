"""LIBERO-VPro B1 camera staleness (arXiv 2609.24350; definitions copied from source/_shared_core/camera_staleness.py), with the world model repairing the stale view at deployment. One camera shows an earlier decision's frame, the other stays current, and the simulator state is untouched. The policy is not retrained.

Repairs. none: the stale frame goes in, as in the benchmark. wm: from the newest real two-view frame received so far, the world model rolls forward through the commands executed since, one chunk per decision, and the drawn view replaces the stale one. Only the robot's own record of its commands is used; the simulator's state is not. The repair is told each frame's decision index, which a timestamped camera provides.

An arm is <setting>:<repair>, for example delay3_agent:wm, or normal. Same tasks and initial states in every arm, paired against the same setting without repair.
Run in vla/.venv from vla/VLA-Adapter with `activate.sh libero`. Usage: stale_eval.py --wm_ckpt <student.pt> --suite libero_spatial --ckpt outputs/LIBERO-Spatial-Pro --arms a,b --episodes lo-hi --out <file.json> [--task_ids a,b] [--workers N]"""
import argparse, json, multiprocessing as mp, os, subprocess, sys, time, types
from math import comb
from multiprocessing.connection import Client, wait
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rot
W = __import__("os").environ["DREAMREPAIR_HOME"]; V = __import__("os").environ["VLA_HOME"]; sys.path.insert(0, f"{W}/tools"); sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools")
import rii_fast
from rii_core import N_IDLE, MAX_STEPS, proprio8

SETTINGS = {f"delay{n}_{c}": dict(mode="delay", lag=n, view=c) for n in (1, 3, 5) for c in ("agent", "wrist")}
SETTINGS.update({f"freeze_{c}": dict(mode="freeze", at=2, view=c) for c in ("agent", "wrist")}); SETTINGS.update({f"replay_{c}": dict(mode="replay", start=1, length=3, view=c) for c in ("agent", "wrist")})


def source_index(k, s):
    if s["mode"] == "delay": return max(0, k - s["lag"])
    if s["mode"] == "freeze": return min(k, s["at"])
    return k if k < s["start"] + s["length"] else s["start"] + ((k - s["start"]) % s["length"])


def worker(conn, suite):
    """renders only at chunk end (tools/rii_fast.py)"""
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


def main():
    ap = argparse.ArgumentParser()
    for a in ("--wm_ckpt", "--arms", "--episodes", "--out", "--suite", "--ckpt"): ap.add_argument(a, required=True)
    ap.add_argument("--task_ids", default=""); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--save_pairs", type=int, default=0)
    args = ap.parse_args(); assert not os.path.exists(args.out), args.out; rii_fast.install(); arms = args.arms.split(",")
    from libero.libero import benchmark
    from rl_vla import Policy
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    from experiments.robot.openvla_utils import resize_image_for_policy
    B = benchmark.get_benchmark_dict()[args.suite](); ids = [int(x) for x in args.task_ids.split(",")] if args.task_ids else list(range(B.n_tasks)); lo, hi = map(int, args.episodes.split("-")); jobs = [dict(task_id=t, episode=e, lang=B.get_task(t).language) for t in ids for e in range(lo, hi + 1)]
    ctx = mp.get_context("spawn"); conns = []; wm = srv = None
    if any(a.endswith(":wm") for a in arms):
        cos = f"{W}/third_party/cosmos-predict2.5"; sock = f"/tmp/vla_rl_wm_stale_{os.getpid()}.sock"; env = dict(os.environ, HF_HOME=f"{V}/hf_cache", IMAGINAIRE_OUTPUT_ROOT=f"{W}/log/cosmos_out", WANDB_MODE="disabled"); env.pop("PYTHONPATH", None); srv = subprocess.Popen([f"{cos}/.venv/bin/python", f"{W}/tools/wm_server.py", sock, args.wm_ckpt, "dmd2_libero_cmd2v_2b_256", "cosmos_predict2/_src/interactive/configs/registry_predict2p5.py", "4", "16"], cwd=cos, env=env, stdout=open(args.out + ".wm.log", "x"), stderr=subprocess.STDOUT)
        while not os.path.exists(sock):
            assert srv.poll() is None, "server died"; time.sleep(5)
        wm = Client(sock, family="AF_UNIX")
    for _ in range(args.workers):
        a, b = ctx.Pipe(); ctx.Process(target=worker, args=(b, args.suite), daemon=True).start(); conns.append(a)
    pol = Policy(types.SimpleNamespace(ckpt=args.ckpt, suite=args.suite, seed=0, resume_iter_dir=None, lora_rank=32, master_fp32=1, freeze_head=False, lr=5e-6)); to_cmd = lambda x: np.stack([invert_gripper_action(normalize_gripper_action(np.asarray(v, np.float64), binarize=True)) for v in pol.unnormalize(x)])
    full = MAX_STEPS[args.suite] + N_IDLE; allres = {}; dec = 0

    for arm in arms:
        name, _, repair = arm.partition(":"); s = SETTINGS.get(name); assert s is not None or name == "normal", arm; todo = list(enumerate(jobs)); live = {}; res = {}; ready = {}; pend = set(); t0 = time.time(); err = []; chunks = 0

        def launch(w):
            if todo: i, j = todo.pop(0); live[w] = dict(i=i, j=j, t=N_IDLE, k=0, H=[], C=[], anchor=-1, pred=None, pk=-1); conns[w].send(("start", dict(task_id=j["task_id"], episode=j["episode"]))); pend.add(w)

        for w in range(len(conns)): launch(w)
        while live:
            for c in (wait([conns[w] for w in pend]) if pend else []):
                w = conns.index(c); pend.discard(w); pk = c.recv(); b = live[w]
                if pk["done"] or b["t"] >= full:
                    res[b["i"]] = bool(pk["done"]); del live[w]; launch(w)
                else: ready[w] = pk
            if pend or not ready: continue
            W_ = list(ready); view = {}
            for w in W_:
                b = live[w]; b["H"].append(ready[w]["frame"]); k = b["k"]; assert len(b["H"]) == k + 1
                if s is None: view[w] = ready[w]["frame"]; continue
                src = source_index(k, s); stale = b["H"][src]; L, Rr = (0, 256) if s["view"] == "agent" else (256, 512)
                if repair == "wm":
                    if src > b["anchor"]: b["anchor"] = src; b["pred"] = stale; b["pk"] = src
                else: f = ready[w]["frame"].copy(); f[:, L:Rr] = stale[:, L:Rr]; view[w] = f
            if s is not None and repair == "wm":
                while True:
                    R = [w for w in W_ if live[w]["pk"] < live[w]["k"]]
                    if not R: break
                    wm.send(("step", np.stack([live[w]["pred"] for w in R]), np.stack([live[w]["C"][live[w]["pk"]] for w in R]).astype(np.float32), dec % 100000)); o = wm.recv(); dec += 1; chunks += len(R)
                    if isinstance(o, tuple): print(o[1]); sys.exit(1)
                    for q, w in zip(o, R): live[w]["pred"] = q[-1]; live[w]["pk"] += 1
                for w in W_:
                    b = live[w]; L, Rr = (0, 256) if s["view"] == "agent" else (256, 512); f = ready[w]["frame"].copy(); f[:, L:Rr] = b["pred"][:, L:Rr]; view[w] = f
                    if b["k"] > b["anchor"]: err.append((float(np.abs(f[:, L:Rr].astype(np.float32) - ready[w]["frame"][:, L:Rr]).mean()), float(np.abs(b["H"][b["anchor"]][:, L:Rr].astype(np.float32) - ready[w]["frame"][:, L:Rr]).mean())))
            G = {}
            for w in W_: G.setdefault(live[w]["j"]["lang"], []).append(w)
            for L_, ws in G.items():
                for c in range(0, len(ws), 16):
                    ww = ws[c:c + 16]; pv = torch.stack([pol.pixel_values(resize_image_for_policy(view[w][:, :256], 224), resize_image_for_policy(view[w][:, 256:], 224)) for w in ww]); pr = np.stack([pol.norm_proprio(proprio8(ready[w]["P"], Rot.from_quat(ready[w]["Q"]), ready[w]["G"])) for w in ww])
                    with torch.inference_mode(): mu = pol.mean(L_, pv, pr).float().cpu().numpy()
                    for w, m in zip(ww, mu):
                        b = live[w]; n = min(8, full - b["t"]); cmd = to_cmd(m); b["C"].append(cmd); b["k"] += 1; b["t"] += n; conns[w].send(("chunk", cmd[:n])); pend.add(w)
            ready.clear()
        out = [res[i] for i in range(len(jobs))]; allres[arm] = out; msg = f"{arm}: {np.mean(out):.3f} on {len(out)} ({(time.time() - t0) / 60:.1f} min)"
        if err: e = np.array(err); msg += f"; pixel error of the view: drawn {np.median(e[:, 0]):.1f}, stale {np.median(e[:, 1]):.1f}; {chunks} chunks drawn"
        ref = name if repair else None
        if ref and ref in allres:
            a, b = np.array(out), np.array(allres[ref]); w_, l_ = int((a & ~b).sum()), int((b & ~a).sum()); N = w_ + l_; msg += f"; vs {ref} {np.mean(b):.3f}: {w_} wins {l_} losses, sign p={min(1, sum(comb(N, q) for q in range(min(w_, l_) + 1)) / 2 ** N * 2) if N else 1:.4f}"
        print(msg, flush=True); json.dump(allres, open(args.out + ".tmp", "w"))
    os.rename(args.out + ".tmp", args.out)
    for c in conns: c.send(("close", None))
    if wm is not None: wm.send(("close",)); srv.wait(timeout=60)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
