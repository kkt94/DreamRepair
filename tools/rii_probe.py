"""Does imagination rank start states like reality? For start states taken from recorded VLA-Adapter-Pro rollouts
(held-out val_rollout episodes, several times per episode), estimate the success probability of the policy (with the
RL exploration noise) from that state twice:
  real      replay the recorded commands from the recorded initial state to time t (reproduces the recorded state to
            ~1e-6), snapshot (exact rewind: MuJoCo state, warm start, controller / gripper / robot internals,
            observables), then K rollouts of the noisy policy, each restored from the snapshot;
  imagined  K branches in the two-view world model from the recorded frame at t: the policy reads the generated
            third-person and wrist views and the proprio predicted by tools/proprio_dyn.py; success = the success judge
            (tools/success_judge.py) above 0.5 on any generated frame.
Both use the same step budget (the suite's max steps after the 10 idle steps) and the same per-branch noise seeds.
Prints per-start rates and the correlation; writes <out>/probe.jsonl and a few imagined videos.

  source vla/activate.sh liberoplus; cd vla/VLA-Adapter
  python ../../vla_rl/tools/rii_probe.py --suite libero_spatial --ckpt outputs/LIBERO-Spatial-Pro --wm_ckpt <.pt> --out <dir>"""
import argparse, collections, json, glob, os, sys, time, subprocess, types
import multiprocessing as mp
from multiprocessing.connection import Client, wait
import numpy as np

W = __import__("os").environ["DREAMREPAIR_HOME"]; V = __import__("os").environ["VLA_HOME"]
sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools"); sys.path.insert(0, f"{W}/tools")
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
N_IDLE = 10


def starts_for(suite, times, n_eps):
    """val_rollout episodes (rec2_to_cosmos.py split: every 10th) x start times (env steps since set_init_state)"""
    out, n = [], 0
    for jf in sorted(glob.glob(f"{W}/data/rollouts_rec2/{suite}/rec2/*.json")):
        base = jf[:-5]
        if not os.path.exists(base + "_full.mp4"): continue
        val = n % 10 == 0; n += 1
        if not val or not os.path.exists(f"{W}/data/rollouts_rec2/{suite}/views/{os.path.basename(base)}_1.mp4"): continue
        j = json.load(open(jf))
        for t in times:
            if t < len(j["steps"]) - 1:
                out.append({"base": base, "task_id": j["task_id"], "lang": j["language"], "t": t, "success_rec": bool(j["success"]),
                            "len_rec": len(j["steps"])})
        if len({s["base"] for s in out}) >= n_eps: break
    return out


def proprio8(pos, quat_xyzw, grip):
    from robosuite.utils.transform_utils import quat2axisangle
    return np.concatenate([pos, quat2axisangle(np.asarray(quat_xyzw, dtype=np.float64)), grip]).astype(np.float64)


# ---------------------------------------------------------------- real branches (exact rewind) -----------------------
def real_worker(conn, suite):
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, f"{V}/VLA-Adapter")
    import copy
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env
    from experiments.robot.libero.run_libero_eval import prepare_observation
    S = benchmark.get_benchmark_dict()[suite](); env = cur = None; snap = None

    def snapshot(inner):
        sim = inner.sim; d = sim.data
        keep = lambda o: copy.deepcopy({k: v for k, v in o.__dict__.items() if isinstance(v, (np.ndarray, float, int, bool, np.floating))})
        return {"state": sim.get_state().flatten().copy(), "warm": d.qacc_warmstart.copy(), "act": None if d.act is None else d.act.copy(),
                "ctrl": d.ctrl.copy(), "timestep": inner.timestep, "cur_time": inner.cur_time,
                "controllers": [copy.deepcopy({k: v for k, v in r.controller.__dict__.items() if isinstance(v, (np.ndarray, float, int, bool, type(None)))}) for r in inner.robots],
                "grippers": [keep(r.gripper) for r in inner.robots], "robots": [keep(r) for r in inner.robots]}

    def restore(inner, s):
        sim = inner.sim; sim.set_state_from_flattened(s["state"]); sim.data.qacc_warmstart[:] = s["warm"]
        if s["act"] is not None: sim.data.act[:] = s["act"]
        sim.data.ctrl[:] = s["ctrl"]; sim.forward(); inner.timestep = s["timestep"]; inner.cur_time = s["cur_time"]
        for r, c in zip(inner.robots, s["controllers"]):
            for k, v in c.items(): setattr(r.controller, k, copy.deepcopy(v))
        for r, g, rb in zip(inner.robots, s["grippers"], s["robots"]):
            for k, v in g.items(): setattr(r.gripper, k, copy.deepcopy(v))
            for k, v in rb.items(): setattr(r, k, copy.deepcopy(v))
        for ob in inner._observables.values(): ob.reset()
        inner._update_observables(force=True)
        return inner._get_observations(force_update=True)

    def packet(obs):
        o, _ = prepare_observation(obs, 224)
        return {"full_image": o["full_image"], "wrist_image": o["wrist_image"], "state": np.asarray(o["state"], np.float64)}

    while True:
        cmd, msg = conn.recv()
        if cmd == "close": break
        if cmd == "start":
            if msg["task_id"] != cur:
                if env is not None: env.close()
                env, _ = get_libero_env(S.get_task(msg["task_id"]), "openvla", resolution=256); cur = msg["task_id"]
            st = json.load(open(msg["base"] + ".json"))["steps"]; sim0 = np.load(msg["base"] + ".npz")["sim_state"]
            env.reset(); obs = env.set_init_state(sim0[0])                  # reset first, as the evaluator does per episode
            for k in range(1, msg["t"] + 1): obs, _, _, _ = env.step(st[k]["action"])
            dev = float(np.abs(env.sim.get_state().flatten() - sim0[msg["t"]]).max())
            snap = snapshot(env.env); conn.send(("ready", {"dev": dev, "pkt": packet(obs)}))
        elif cmd == "restore":
            conn.send(("ready", {"pkt": packet(restore(env.env, snap))}))
        elif cmd == "chunk":
            done = False
            for a in msg:
                obs, r, done, _ = env.step(a.tolist())
                if done: break
            conn.send(("obs", {"pkt": packet(obs), "done": bool(done)}))


def run_real(policy, starts, args, sig):
    import torch
    from rl_vla import sample_noise
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    ctx = mp.get_context("spawn"); conns = []
    for w in range(args.workers):
        a, b = ctx.Pipe(); ctx.Process(target=real_worker, args=(b, args.suite), daemon=True).start(); conns.append(a)
    budget = MAX_STEPS[args.suite] + N_IDLE
    jobs = collections.deque((i, k) for i in range(len(starts)) for k in range(args.K))
    st, res, devs = {}, collections.defaultdict(list), {}
    started = {}                                                        # worker -> start index whose snapshot it holds

    def launch(w):
        if not jobs: return False
        pick = next((x for x in jobs if started.get(w) == x[0]), jobs[0]); jobs.remove(pick); i, k = pick
        st[w] = {"i": i, "k": k, "t": starts[i]["t"], "gen": torch.Generator().manual_seed(args.seed * 100003 + i * 101 + k)}
        if started.get(w) == i: conns[w].send(("restore", None))
        else: conns[w].send(("start", starts[i])); started[w] = i
        return True

    for w in range(len(conns)): launch(w)
    t0 = time.time()
    while st:
        ready = wait([conns[w] for w in st]); queries = []
        for w in list(st):
            if conns[w] not in ready: continue
            kind, msg = conns[w].recv(); s = st[w]
            if "dev" in msg: devs[s["i"]] = msg["dev"]
            if kind == "obs" and (msg["done"] or s["t"] >= budget):
                res[s["i"]].append(bool(msg["done"])); del st[w]; launch(w); continue
            queries.append((w, msg["pkt"]))
        by_lang = collections.defaultdict(list)
        for w, pk in queries: by_lang[starts[st[w]["i"]]["lang"]].append((w, pk))
        for lang, items in by_lang.items():
            pv = torch.stack([policy.pixel_values(pk["full_image"], pk["wrist_image"]) for _, pk in items])
            pr = np.stack([policy.norm_proprio(pk["state"]) for _, pk in items])
            with torch.inference_mode(): mu = policy.mean(lang, pv, pr).cpu()
            for j, (w, _) in enumerate(items):
                s = st[w]; a = mu[j] + sample_noise(mu[j].shape, sig, "gaussian", s["gen"])
                n = min(8, budget - s["t"]); s["t"] += n
                acts = [invert_gripper_action(normalize_gripper_action(np.asarray(x, np.float64), binarize=True)) for x in policy.unnormalize(a.numpy())[:n]]
                conns[w].send(("chunk", np.stack(acts)))
    for c in conns: c.send(("close", None))
    print(f"[real] {sum(len(v) for v in res.values())} branches in {time.time() - t0:.0f} s; replay deviation max {max(devs.values()):.1e}", flush=True)
    return res, devs


# ---------------------------------------------------------------- imagined branches ----------------------------------
def run_imagined(policy, starts, args, sig):
    import torch; import vid_io as mediapy
    from scipy.spatial.transform import Rotation as Rot
    from rl_vla import sample_noise
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    from experiments.robot.openvla_utils import resize_image_for_policy
    from proprio_dyn import Dyn
    from success_judge import Judge, norm_lang
    dyn = Dyn(); dyn.load_state_dict(torch.load(f"{W}/data/proprio_dyn.pt", map_location="cpu")); dyn.eval()
    jd = torch.load(os.environ.get("JUDGE_PT", f"{W}/data/success_judge.pt"), map_location="cpu"); judge = Judge(len(jd["tasks"])); judge.load_state_dict(jd["model"]); judge.eval()
    tix = {t: i for i, t in enumerate(jd["tasks"])}
    wm = Client(args.sock, family="AF_UNIX"); wm.send(("info",)); info = wm.recv(); K = info["K"]
    assert K == 8, f"world-model chunk {K} != policy chunk 8"
    budget = MAX_STEPS[args.suite] + N_IDLE
    br = []                                                              # one dict per branch
    for i, s in enumerate(starts):
        b = os.path.basename(s["base"]); vdir = f"{W}/data/rollouts_rec2/{args.suite}/views"
        v0, v1 = mediapy.read_video(f"{vdir}/{b}_0.mp4"), mediapy.read_video(f"{vdir}/{b}_1.mp4")
        st = json.load(open(s["base"] + ".json"))["steps"]; t = s["t"]
        P = [np.array(st[t - 1]["pos"]), np.array(st[t]["pos"])]; Q = [Rot.from_quat(st[t - 1]["quat"]), Rot.from_quat(st[t]["quat"])]
        G = [np.array(st[t - 1]["grip"], float), np.array(st[t]["grip"], float)]
        prev_cmd = np.array(st[t]["action"] if st[t]["action"] is not None else [0] * 6 + [-1], float)
        for k in range(args.K):
            import torch as _t
            br.append({"i": i, "k": k, "t": t, "frame": np.concatenate([v0[t], v1[t]], 1), "P": list(P), "Q": list(Q), "G": list(G),
                       "prev_cmd": prev_cmd, "done": False, "success": False, "lang": s["lang"],
                       "gen": _t.Generator().manual_seed(args.seed * 100003 + i * 101 + k), "ps": [], "video": [] if (i < args.save_videos and k < 2) else None})
    t0, calls = time.time(), 0
    while True:
        act = [b for b in br if not b["done"]]
        if not act: break
        for c in range(0, len(act), args.wm_batch):
            grp = act[c:c + args.wm_batch]; cmds = []
            by_lang = collections.defaultdict(list)
            for b in grp: by_lang[b["lang"]].append(b)
            for lang, items in by_lang.items():
                pv = torch.stack([policy.pixel_values(resize_image_for_policy(b["frame"][:, :256], 224), resize_image_for_policy(b["frame"][:, 256:], 224)) for b in items])
                pr = np.stack([policy.norm_proprio(proprio8(b["P"][-1], b["Q"][-1].as_quat(), b["G"][-1])) for b in items])
                with torch.inference_mode(): mu = policy.mean(lang, pv, pr).cpu()
                for j, b in enumerate(items):
                    a = mu[j] + sample_noise(mu[j].shape, sig, "gaussian", b["gen"])
                    b["cmd"] = np.stack([invert_gripper_action(normalize_gripper_action(np.asarray(x, np.float64), binarize=True)) for x in policy.unnormalize(a.numpy())])
            wm.send(("step", np.stack([b["frame"] for b in grp]), np.stack([b["cmd"] for b in grp]).astype(np.float32), args.seed * 7919 + calls))
            out = wm.recv(); calls += 1
            if isinstance(out, tuple): raise RuntimeError(out[1])
            with torch.no_grad():
                for b, fr in zip(grp, out):
                    for h in range(8):                                   # proprio after each command
                        x = np.concatenate([(b["P"][-1] - b["P"][-2]) * 100, (b["Q"][-2].inv() * b["Q"][-1]).as_rotvec() * 10,
                                            b["Q"][-1].as_matrix()[:, :2].T.ravel(), b["G"][-1] * 25, b["cmd"][h], b["prev_cmd"]])
                        y = dyn(torch.tensor(x, dtype=torch.float32)[None])[0].double().numpy()
                        b["P"] = [b["P"][-1], b["P"][-1] + y[:3] / 100]; b["Q"] = [b["Q"][-1], b["Q"][-1] * Rot.from_rotvec(y[3:6] / 10)]
                        b["G"] = [b["G"][-1], y[6:8] / 25]; b["prev_cmd"] = b["cmd"][h]
                    p = torch.sigmoid(judge(torch.from_numpy(np.ascontiguousarray(fr[:, ::2, ::2])), torch.full((8,), tix[norm_lang(b["lang"])]))).numpy()
                    b["t"] += 8; b["frame"] = fr[-1]; b["ps"] += [round(float(x), 4) for x in p]
                    if b["video"] is not None: b["video"] += list(fr)
                    if (p > 0.5).any(): b["done"] = b["success"] = True; b["p_hit"] = float(p.max())
                    elif b["t"] >= budget: b["done"] = True
        print(f"[imagined] {sum(b['done'] for b in br)}/{len(br)} branches done, {calls} world-model calls, {time.time() - t0:.0f} s", flush=True)
    res = collections.defaultdict(list)
    with open(f"{args.out}/imagined_branches.jsonl", "w") as f:                # judge score per generated frame
        for b in br: f.write(json.dumps({"start": b["i"], "k": b["k"], "success": b["success"], "ps": b["ps"]}) + "\n")
    for b in br:
        res[b["i"]].append(b["success"])
        if b["video"]: mediapy.write_video(f"{args.out}/imagined_s{b['i']:03d}_k{b['k']}_{'ok' if b['success'] else 'fail'}.mp4", np.stack(b["video"]), fps=20)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial"); ap.add_argument("--ckpt", default="outputs/LIBERO-Spatial-Pro")
    ap.add_argument("--times", default="10,42,74,106"); ap.add_argument("--n_eps", type=int, default=35)
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--wm_ckpt"); ap.add_argument("--wm_exp", default="ac_libero_cmd2v_2b_256")
    ap.add_argument("--wm_cfg", default="cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py")
    ap.add_argument("--wm_steps", type=int, default=35); ap.add_argument("--wm_batch", type=int, default=32)
    ap.add_argument("--sock", default="/tmp/vla_rl_wm.sock"); ap.add_argument("--out", required=True)
    ap.add_argument("--save_videos", type=int, default=6); ap.add_argument("--skip_real", action="store_true")
    ap.add_argument("--real_from", help="probe.jsonl of an earlier run with the same starts: reuse its real rates")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    import torch
    from rl_vla import Policy
    starts = starts_for(args.suite, [int(x) for x in args.times.split(",")], args.n_eps)
    print(f"{len(starts)} start states from {len({s['base'] for s in starts})} held-out episodes", flush=True)
    pa = types.SimpleNamespace(ckpt=args.ckpt, suite=args.suite, seed=args.seed, resume_iter_dir=None, lora_rank=8,
                               master_fp32=0, freeze_head=True, lr=0.0)
    policy = Policy(pa)
    sig = torch.tensor([args.sigma] * 6 + [args.sigma], dtype=torch.float32)
    srv = None
    if args.wm_ckpt:
        if os.path.exists(args.sock): os.remove(args.sock)
        cos = f"{W}/third_party/cosmos-predict2.5"
        env = dict(os.environ, HF_HOME=f"{V}/hf_cache", IMAGINAIRE_OUTPUT_ROOT=f"{W}/log/cosmos_out", WANDB_MODE="disabled")
        env.pop("PYTHONPATH", None)
        srv = subprocess.Popen([f"{cos}/.venv/bin/python", f"{W}/tools/wm_server.py", args.sock, args.wm_ckpt, args.wm_exp, args.wm_cfg,
                                str(args.wm_steps), str(args.wm_batch)], cwd=cos, env=env, stdout=open(f"{args.out}/wm_server.log", "w"), stderr=subprocess.STDOUT)
    real = ({}, {}) if args.skip_real else run_real(policy, starts, args, sig)
    if not args.skip_real:                                                    # kept even if the imagined half fails
        with open(f"{args.out}/real.jsonl", "w") as f:
            for i, s in enumerate(starts):
                f.write(json.dumps({"start": i, "episode": os.path.basename(s["base"]), "t": s["t"], "success_rec": s["success_rec"],
                                    "real": float(np.mean(real[0][i])) if i in real[0] else None, "imagined": None,
                                    "replay_dev": real[1].get(i)}) + "\n")
    if args.real_from:
        prev = [json.loads(l) for l in open(args.real_from)]
        assert [(p["episode"], p["t"]) for p in prev] == [(os.path.basename(s["base"]), s["t"]) for s in starts], "different starts"
        real = ({p["start"]: [p["real"]] for p in prev if p["real"] is not None}, {p["start"]: p["replay_dev"] for p in prev})
    if srv is not None:
        while not os.path.exists(args.sock):
            assert srv.poll() is None, "world-model server died (see wm_server.log)"; time.sleep(5)
        try:
            imag = run_imagined(policy, starts, args, sig)
        finally:                                                              # never leave the server holding the GPU
            srv.terminate(); srv.wait(timeout=60)
    else:
        imag = {}
    rows = []
    with open(f"{args.out}/probe.jsonl", "w") as f:
        for i, s in enumerate(starts):
            r = {"start": i, "episode": os.path.basename(s["base"]), "t": s["t"], "success_rec": s["success_rec"],
                 "real": float(np.mean(real[0][i])) if i in real[0] else None, "imagined": float(np.mean(imag[i])) if i in imag else None,
                 "replay_dev": real[1].get(i)}
            f.write(json.dumps(r) + "\n"); rows.append(r)
            print(f"{r['episode']:>14s} t={s['t']:3d} recorded={'ok ' if s['success_rec'] else 'fail'} real={r['real']} imagined={r['imagined']}", flush=True)
    both = [(r["real"], r["imagined"]) for r in rows if r["real"] is not None and r["imagined"] is not None]
    if len(both) > 2:
        x, y = np.array(both).T
        from scipy.stats import pearsonr, spearmanr
        print(f"real vs imagined over {len(both)} starts: Pearson {pearsonr(x, y)[0]:.3f}, Spearman {spearmanr(x, y)[0]:.3f}; "
              f"mean real {x.mean():.3f}, mean imagined {y.mean():.3f}, mean |diff| {np.abs(x - y).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
