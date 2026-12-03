"""Data for teaching the world model to recover from its own drawings. The frozen VLA runs blind: both cameras off from a decision drawn per run from {0, 1, 2, 4, 8}, drawn frames in, real joints in. At every decision one 9-frame sample is saved: frame 0 is what the VLA saw, frames 1-8 are the real frames the 8 executed commands produced. Episodes are outside the evaluation range. Format of data/libero_cosmos2v, one short episode per sample. The simulator supplies targets for training the world model only; the VLA is not trained.
Run in vla/.venv from vla/VLA-Adapter with `activate.sh libero`. Usage: chain_collect.py --wm_ckpt <pt> --suite libero_spatial --rlds libero_spatial_no_noops --ckpt outputs/LIBERO-Spatial-Pro --out <data dir> [--episodes 10-19] [--workers 4]"""
import argparse, json, multiprocessing as mp, os, subprocess, sys, time, types
from multiprocessing.connection import Client, wait
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rot
W = __import__("os").environ["DREAMREPAIR_HOME"]; V = __import__("os").environ["VLA_HOME"]; sys.path.insert(0, f"{W}/tools"); sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools")
import rii_fast, vid_io
from rii_core import N_IDLE, MAX_STEPS, proprio8


def worker(conn, suite):
    os.environ.setdefault("MUJOCO_GL", "egl"); sys.path.insert(0, f"{V}/VLA-Adapter"); sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools")
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action
    from experiments.robot.libero.run_libero_eval import prepare_observation
    B = benchmark.get_benchmark_dict()[suite](); env = cur = init = None; dummy = get_libero_dummy_action("openvla")

    def fr(obs):
        o, _ = prepare_observation(obs, 256); return np.concatenate([o["full_image"], o["wrist_image"]], 1)

    def state(obs, done=False, seq=None):
        return {"frame": fr(obs), "P": np.asarray(obs["robot0_eef_pos"]).copy(), "Q": np.asarray(obs["robot0_eef_quat"]).copy(), "G": np.asarray(obs["robot0_gripper_qpos"], float).copy(), "done": done, "seq": seq}

    while True:
        cmd, msg = conn.recv()
        if cmd == "close": break
        if cmd == "start":
            if msg["task_id"] != cur:
                if env is not None: env.close()
                env, _ = get_libero_env(B.get_task(msg["task_id"]), "openvla", resolution=256); cur = msg["task_id"]; init = B.get_task_init_states(cur)
            rii_fast.cameras(env.env, True); env.reset(); env.set_init_state(init[msg["episode"]]); obs, _ = rii_fast.steps(env, [dummy] * N_IDLE); conn.send(state(obs))
        elif cmd == "chunk":
            rii_fast.cameras(env.env, True); seq = []; done = False
            for a in msg.tolist():
                obs, _, done, _ = env.step(a); seq.append(fr(obs))
                if done: break
            conn.send(state(obs, bool(done), np.stack(seq)))


def main():
    ap = argparse.ArgumentParser()
    for a in ("--wm_ckpt", "--suite", "--rlds", "--ckpt", "--out"): ap.add_argument(a, required=True)
    ap.add_argument("--episodes", default="10-19"); ap.add_argument("--task_ids", default=""); ap.add_argument("--workers", type=int, default=4); args = ap.parse_args(); rii_fast.install()
    from libero.libero import benchmark
    from rl_vla import Policy
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    from experiments.robot.openvla_utils import resize_image_for_policy
    for d in ("annotation/train", "annotation/val", "videos/train", "videos/val"): os.makedirs(f"{args.out}/{d}", exist_ok=True)
    B = benchmark.get_benchmark_dict()[args.suite](); lo, hi = map(int, args.episodes.split("-")); rng = np.random.default_rng(hash(args.suite) % 10000 if False else sum(map(ord, args.suite))); jobs = [dict(task_id=t, episode=e, lang=B.get_task(t).language, blind=int(rng.choice([0, 1, 2, 4, 8]))) for t in ([int(x) for x in args.task_ids.split(",")] if args.task_ids else range(B.n_tasks)) for e in range(lo, hi + 1)]
    ctx = mp.get_context("spawn"); cos = f"{W}/third_party/cosmos-predict2.5"; sock = f"/tmp/vla_rl_wm_chain_{os.getpid()}.sock"; env = dict(os.environ, HF_HOME=f"{V}/hf_cache", IMAGINAIRE_OUTPUT_ROOT=f"{W}/log/cosmos_out", WANDB_MODE="disabled"); env.pop("PYTHONPATH", None); srv = subprocess.Popen([f"{cos}/.venv/bin/python", f"{W}/tools/wm_server.py", sock, args.wm_ckpt, "dmd2_libero_cmd2v_2b_256", "cosmos_predict2/_src/interactive/configs/registry_predict2p5.py", "4", "16"], cwd=cos, env=env, stdout=open(f"{args.out}/{args.suite}.wm.log", "w"), stderr=subprocess.STDOUT)
    while not os.path.exists(sock):
        assert srv.poll() is None, "server died"; time.sleep(5)
    wm = Client(sock, family="AF_UNIX"); conns = []
    for _ in range(args.workers):
        a, b = ctx.Pipe(); ctx.Process(target=worker, args=(b, args.suite), daemon=True).start(); conns.append(a)
    pol = Policy(types.SimpleNamespace(ckpt=args.ckpt, suite=args.suite, seed=0, resume_iter_dir=None, lora_rank=32, master_fp32=1, freeze_head=False, lr=5e-6)); to_cmd = lambda x: np.stack([invert_gripper_action(normalize_gripper_action(np.asarray(v, np.float64), binarize=True)) for v in pol.unnormalize(x)]); full = MAX_STEPS[args.suite] + N_IDLE; dec = 0; todo = list(enumerate(jobs)); live = {}; ready = {}; pend = set(); t0 = time.time(); nsamp = 0; ok = []

    def save(b, seq):
        nonlocal nsamp
        j = b["j"]; name = f"{args.rlds}_t{j['task_id']}_e{j['episode']}_k{b['k'] - 1:03d}"; split = "val" if nsamp % 200 == 199 else "train"; v = np.concatenate([b["view"][None], seq], 0); vp = [f"videos/{split}/{name}_{c}.mp4" for c in (0, 1)]
        vid_io.write_video(f"{args.out}/{vp[0]}", v[:, :, :256], fps=20); vid_io.write_video(f"{args.out}/{vp[1]}", v[:, :, 256:], fps=20)
        json.dump(dict(state=[[0.0] * 6] * 9, continuous_gripper_state=[0.0] * 9, action=b["cmd"].tolist() + [b["cmd"][-1].tolist()], language=j["lang"], suite=args.rlds, videos=[dict(video_path=p) for p in vp], episode_metadata=dict(is_eval=False, source="chain", n_frames=9, depth=b["k"] - 1 - j["blind"]), episode_id=name), open(f"{args.out}/annotation/{split}/{name}.json", "w")); nsamp += 1

    def launch(w):
        if todo: i, j = todo.pop(0); live[w] = dict(i=i, j=j, t=N_IDLE, k=0, view=None, cmd=None); conns[w].send(("start", dict(task_id=j["task_id"], episode=j["episode"]))); pend.add(w)

    for w in range(len(conns)): launch(w)
    while live:
        for c in (wait([conns[w] for w in pend]) if pend else []):
            w = conns.index(c); pend.discard(w); p = c.recv(); b = live[w]
            if p["seq"] is not None and len(p["seq"]) == 8: save(b, p["seq"])
            if p["done"] or b["t"] >= full:
                ok.append(bool(p["done"])); del live[w]; launch(w)
                if len(ok) % 10 == 0: print(f"{len(ok)}/{len(jobs)} episodes, {nsamp} samples, blind success {np.mean(ok):.2f}, {(time.time() - t0) / 60:.1f} min", flush=True)
            else: ready[w] = p
        if pend or not ready: continue
        Ws = list(ready); view = {}; go = [w for w in Ws if live[w]["k"] > live[w]["j"]["blind"]]
        for w in Ws:
            if w not in go: view[w] = ready[w]["frame"]
        if go:
            o = (wm.send(("step", np.stack([live[w]["view"] for w in go]), np.stack([live[w]["cmd"] for w in go]).astype(np.float32), dec % 100000)), wm.recv())[1]; dec += 1
            if isinstance(o, tuple): print(o[1]); sys.exit(1)
            for q, w in zip(o, go): view[w] = q[-1]
        G = {}
        for w in Ws: G.setdefault(live[w]["j"]["lang"], []).append(w)
        for L_, ws in G.items():
            for c in range(0, len(ws), 16):
                ww = ws[c:c + 16]; pv = torch.stack([pol.pixel_values(resize_image_for_policy(view[w][:, :256], 224), resize_image_for_policy(view[w][:, 256:], 224)) for w in ww]); pr = np.stack([pol.norm_proprio(proprio8(ready[w]["P"], Rot.from_quat(ready[w]["Q"]), ready[w]["G"])) for w in ww])
                with torch.inference_mode(): mu = pol.mean(L_, pv, pr).float().cpu().numpy()
                for w, m in zip(ww, mu):
                    b = live[w]; n = min(8, full - b["t"]); cmd = to_cmd(m); b["cmd"] = cmd; b["view"] = view[w]; b["k"] += 1; b["t"] += n; conns[w].send(("chunk", cmd[:n])); pend.add(w)
        ready.clear()
    [c.send(("close", None)) for c in conns]; wm.send(("close",)); srv.wait(timeout=60); print(f"samples {nsamp}", flush=True); print("DONE", flush=True)


if __name__ == "__main__":
    main()
