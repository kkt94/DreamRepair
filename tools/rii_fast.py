"""Speedups for rr_train.py and rii_train.py that keep their code as is (other arms import it). install() swaps in:
  stub lm_head       the policy's vocabulary logits are never used: same mu, far less VRAM (tools/bench_speedups.py)
  fast_real_worker   rii_probe.real_worker without camera rendering inside a chunk or during replay; the frames are
                     rendered once at the chunk end
  FastImaginer       rii_core.Imaginer without generating finished branches: with twins the batch layout and seeds are
                     unchanged and a sub-batch is skipped only when all its branches are done; without twins only live
                     rows are sent. Proprio model and success judge run batched on the GPU.
Self-check of the worker and the batched proprio/judge against the originals: python rii_fast.py"""
import collections, copy, json, os, sys, time
import numpy as np, torch
W = __import__("os").environ["DREAMREPAIR_HOME"]; V = __import__("os").environ["VLA_HOME"]
sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools"); sys.path.insert(0, f"{W}/tools")
from scipy.spatial.transform import Rotation as Rot
import rii_core
from rii_core import Imaginer, noise, proprio8
CAMS = ("agentview_image", "robot0_eye_in_hand_image")


def cameras(inner, on):
    """turns the rendering in the camera sensors on or off. The observables stay enabled, so their sampling clocks and the
    sub-step of the chunk-end sample are unchanged (an env.reset can rebuild them, hence the check)"""
    for c in CAMS:
        ob = inner._observables[c]
        if not hasattr(ob._sensor, "fast"):
            ob._sensor = lazy_sensor(ob._sensor)
        ob._sensor.fast["on"] = on


def lazy_sensor(real):
    st = {"on": True, "last": None}

    def sensor(obs_cache):
        if st["on"] or st["last"] is None: st["last"] = real(obs_cache)
        return st["last"]

    sensor.fast = st; sensor.__name__ = real.__name__; sensor.__modality__ = real.__modality__
    return sensor


def steps(env, acts):
    """env.step over acts, rendering in the last step only"""
    cameras(env.env, False); obs = done = None
    for k, a in enumerate(acts):
        if k == len(acts) - 1: cameras(env.env, True)
        obs, _, done, _ = env.step(a)
        if done: break
    return obs, bool(done)


def fast_real_worker(conn, suite):
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, f"{V}/VLA-Adapter")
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
        cameras(inner, True); inner._update_observables(force=True)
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
            cameras(env.env, True); env.reset(); env.set_init_state(sim0[0])
            obs, _ = steps(env, [st[k]["action"] for k in range(1, msg["t"] + 1)])
            dev = float(np.abs(env.sim.get_state().flatten() - sim0[msg["t"]]).max())
            snap = snapshot(env.env); conn.send(("ready", {"dev": dev, "pkt": packet(obs)}))
        elif cmd == "restore":
            conn.send(("ready", {"pkt": packet(restore(env.env, snap))}))
        elif cmd == "chunk":
            obs, done = steps(env, msg.tolist())
            conn.send(("obs", {"pkt": packet(obs), "done": done}))


def strip_lm_head(policy):
    heads = [m for name, m in policy.inner.named_modules() if name.endswith("lm_head")]
    assert heads
    for h in heads: h.forward = lambda x, *a, **k: x[..., :1]


class FastImaginer(Imaginer):
    common_noise = bool(os.environ.get("COMMON_NOISE"))

    def __init__(self, sock, judge_thr=0.5, wm_batch=32):
        super().__init__(sock, judge_thr)
        self.mb = wm_batch; self.dyn.cuda(); self.judge.cuda()

    @torch.no_grad()
    def _advance_many(self, bs, frs):
        """_advance for many branches; frs [n, 8, 256, 512, 3]"""
        n = len(bs)
        P0, P1 = np.stack([b["P"][-2] for b in bs]), np.stack([b["P"][-1] for b in bs])
        Q0 = Rot.from_quat(np.stack([b["Q"][-2].as_quat() for b in bs])); Q1 = Rot.from_quat(np.stack([b["Q"][-1].as_quat() for b in bs]))
        G = np.stack([b["G"][-1] for b in bs]); prev = np.stack([b["prev_cmd"] for b in bs]); cmd = np.stack([b["cmd"] for b in bs])
        G0 = G
        for h in range(8):
            x = np.concatenate([(P1 - P0) * 100, (Q0.inv() * Q1).as_rotvec() * 10, Q1.as_matrix()[:, :, :2].transpose(0, 2, 1).reshape(n, -1), G * 25, cmd[:, h], prev], 1)
            y = self.dyn(torch.tensor(x, dtype=torch.float32).cuda()).double().cpu().numpy()
            P0, P1 = P1, P1 + y[:, :3] / 100; Q0, Q1 = Q1, Q1 * Rot.from_rotvec(y[:, 3:6] / 10)
            G0, G = G, y[:, 6:8] / 25; prev = cmd[:, h]
        tix = torch.tensor([self.tix[self.norm_lang(b["lang"])] for b in bs]).repeat_interleave(8).cuda()
        im = torch.from_numpy(np.ascontiguousarray(frs[:, :, ::2, ::2])).flatten(0, 1).cuda()
        p = torch.cat([torch.sigmoid(self.judge(im[c:c + 1024], tix[c:c + 1024])) for c in range(0, len(im), 1024)]).reshape(n, 8).cpu().numpy()
        for j, b in enumerate(bs):
            b["P"] = [P0[j], P1[j]]; b["Q"] = [Q0[j], Q1[j]]; b["G"] = [G0[j], G[j]]; b["prev_cmd"] = prev[j]
            b["frame"] = frs[j, -1]; b["used"] += 8
            if b["video"] is not None: b["video"] += list(frs[j])
            if (p[j] > self.thr).any(): b["done"] = b["success"] = True
            elif b["used"] >= b["budget"]: b["done"] = True

    def rollout(self, policy, starts, G, sig, seed, twin=False, record=True, max_chunks=None, wm_seed=0, videos=0):
        from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
        from experiments.robot.openvla_utils import resize_image_for_policy
        mk = lambda s, i, k, tw: {"i": i, "k": k, "twin": tw, "frame": s["frame"], "P": list(s["P"]), "Q": list(s["Q"]), "G": list(s["G"]),
                                  "prev_cmd": s["prev_cmd"], "lang": s["lang"], "budget": s["budget"] if max_chunks is None else min(s["budget"], 8 * max_chunks),
                                  "used": 0, "chunks": 0, "done": False, "success": False, "samples": [],
                                  "video": [] if (i < videos and k == 0) else None}
        orig = [mk(s, i, k, False) for i, s in enumerate(starts) for k in range(G)]
        tw = [mk(s, i, k, True) for i, s in enumerate(starts) for k in range(G)] if twin else []
        step = 0
        while not all(b["done"] for b in orig + tw):
            for side in ([orig, tw] if twin else [orig]):
                cmds = np.zeros((len(side), 8, 7), np.float32)
                live = [j for j, b in enumerate(side) if not b["done"]]
                if not live: continue
                by_lang = collections.defaultdict(list)
                for j in live: by_lang[side[j]["lang"]].append(j)
                for lang, js in by_lang.items():
                    bs = [side[j] for j in js]
                    pv = torch.stack([policy.pixel_values(resize_image_for_policy(b["frame"][:, :256], 224), resize_image_for_policy(b["frame"][:, 256:], 224)) for b in bs])
                    pr = np.stack([policy.norm_proprio(proprio8(b["P"][-1], b["Q"][-1], b["G"][-1])) for b in bs])
                    with torch.inference_mode():
                        mu = torch.cat([policy.mean(lang, pv[c:c + 32], pr[c:c + 32]) for c in range(0, len(bs), 32)]).cpu()
                    for q, (j, b, m) in enumerate(zip(js, bs, mu)):
                        br_id = b["i"] * 1000 + b["k"] + (500 if (b["twin"] and b["chunks"] == 0) else 0)
                        a = m + noise(seed, br_id, b["chunks"], m.shape, sig)
                        b["cmd"] = np.stack([invert_gripper_action(normalize_gripper_action(np.asarray(x, np.float64), binarize=True))
                                             for x in policy.unnormalize(a.numpy())])
                        cmds[j] = b["cmd"]
                        if record:
                            b["samples"].append({"pv": pv[q], "proprio": pr[q], "mu_old": m.numpy().astype(np.float32),
                                                 "a": a.numpy().astype(np.float32), "chunk": b["chunks"], "lang": lang, "n_exec": 8})
                frames = np.stack([b["frame"] for b in side]); sd = wm_seed * 100_003 + step
                if twin:                                                       # same layout and seeds as Imaginer: twins share rows
                    out = {}
                    for c in range(0, len(side), self.mb):
                        if any(not side[j]["done"] for j in range(c, min(c + self.mb, len(side)))):
                            o = self._wm(frames[c:c + self.mb], cmds[c:c + self.mb], sd + c)
                            out.update({c + q: o[q] for q in range(len(o))})
                    fr = np.stack([out[j] for j in live])
                elif self.common_noise:                                        # branches of one start share their generation noise
                    t0 = time.time(); self.wm.send(("step", frames[live], cmds[live].astype(np.float32), sd, [side[j]["i"] for j in live])); fr = self.wm.recv()
                    if isinstance(fr, tuple): raise RuntimeError(fr[1])
                    self.calls += 1; self.wm_seconds += time.time() - t0
                else:
                    fr = self._wm(frames[live], cmds[live], sd)
                for j in live: side[j]["chunks"] += 1
                self._advance_many([side[j] for j in live], fr)
            step += 1
        return orig + tw


def install(wm_batch=None):
    """call before the trainer's main()"""
    import rl_vla
    base = rl_vla.Policy

    def Policy(a):
        p = base(a); strip_lm_head(p); return p

    rl_vla.Policy = Policy
    import rii_probe
    rii_probe.real_worker = fast_real_worker                               # rii_train's evaluation pool
    if "rr_train" in sys.modules: sys.modules["rr_train"].real_worker = fast_real_worker
    if "rii_train" in sys.modules: sys.modules["rii_train"].Imaginer = lambda sock: FastImaginer(sock, wm_batch=wm_batch)


def check():
    """the fast worker against rii_probe.real_worker on the same commands, and the batched proprio + judge against _advance"""
    import glob, multiprocessing as mp, time
    from rii_probe import real_worker
    f = next(x for x in sorted(glob.glob(f"{W}/data/rollouts_rec2/libero_spatial/rec2/*.json")) if len(json.load(open(x))["steps"]) > 110); j = json.load(open(f))
    acts = np.array([s["action"] for s in j["steps"][11:107]]).reshape(-1, 8, 7)
    s = {"base": f[:-5], "task_id": j["task_id"], "t": 10}; ctx = mp.get_context("spawn"); res = {}
    for name, fn in (("orig", real_worker), ("fast", fast_real_worker)):
        a, b = ctx.Pipe(); ctx.Process(target=fn, args=(b, "libero_spatial"), daemon=True).start()
        a.send(("start", s)); pk = [a.recv()[1]["pkt"]]; t0 = time.time()
        for c in acts: a.send(("chunk", c)); pk.append(a.recv()[1]["pkt"])
        dt = (time.time() - t0) / len(acts)
        a.send(("restore", None)); pk.append(a.recv()[1]["pkt"]); a.send(("chunk", acts[0])); pk.append(a.recv()[1]["pkt"])
        a.send(("close", None)); res[name] = (dt, pk)
    o, q = res["orig"][1], res["fast"][1]
    print(json.dumps({"s_per_chunk_orig": res["orig"][0], "s_per_chunk_fast": res["fast"][0], "ratio": res["orig"][0] / res["fast"][0],
                      "packets": len(o), "images_identical": all(np.array_equal(x[k], y[k]) for x, y in zip(o, q) for k in ("full_image", "wrist_image")),
                      "image_max_diff": max(int(np.abs(x[k].astype(int) - y[k].astype(int)).max()) for x, y in zip(o, q) for k in ("full_image", "wrist_image")),
                      "state_max_diff": max(float(np.abs(x["state"] - y["state"]).max()) for x, y in zip(o, q))}), flush=True)
    from proprio_dyn import Dyn
    from success_judge import Judge, norm_lang
    im = object.__new__(FastImaginer)
    im.dyn = Dyn(); im.dyn.load_state_dict(torch.load(f"{W}/data/proprio_dyn.pt", map_location="cpu")); im.dyn.eval()
    jd = torch.load(f"{W}/data/success_judge_v2.pt", map_location="cpu"); im.judge = Judge(len(jd["tasks"])); im.judge.load_state_dict(jd["model"]); im.judge.eval()
    im.tix = {t: i for i, t in enumerate(jd["tasks"])}; im.thr = 0.5; im.norm_lang = norm_lang; rng = np.random.default_rng(0)
    mk = lambda: {"P": [np.array([.1, 0, 1.]), np.array([.101, 0, 1.])], "Q": [Rot.from_euler("xyz", [3.1, 0, 0]), Rot.from_euler("xyz", [3.1, 0, .01])],
                  "G": [np.array([.04, -.04]), np.array([.04, -.04])], "prev_cmd": np.zeros(7), "cmd": None, "lang": jd["tasks"][k % len(jd["tasks"])],
                  "budget": 400, "used": 0, "done": False, "success": False, "video": None}
    A, B, frs = [], [], rng.integers(0, 255, (16, 8, 256, 512, 3), dtype=np.uint8)
    for k in range(16):
        c = rng.uniform(-.5, .5, (8, 7)); a, b = mk(), mk(); a["cmd"] = c; b["cmd"] = c; A.append(a); B.append(b)
    for b, fr in zip(A, frs): Imaginer._advance(im, b, fr)
    im.dyn.cuda(); im.judge.cuda(); im._advance_many(B, frs)
    print(json.dumps({"proprio_P_max_diff": max(float(np.abs(a["P"][-1] - b["P"][-1]).max()) for a, b in zip(A, B)),
                      "proprio_Q_max_diff": max(float(np.abs(a["Q"][-1].as_matrix() - b["Q"][-1].as_matrix()).max()) for a, b in zip(A, B)),
                      "same_done": [a["done"] for a in A] == [b["done"] for b in B]}), flush=True)


if __name__ == "__main__":
    check()


class VisionImaginer(FastImaginer):
    """FastImaginer whose proprio is re-read from each generated chunk-end frame (tools/vision_proprio.py), with the open-loop model
    only between frames, so it cannot drift from what the images show"""

    def __init__(self, sock, vision_pt, wm_batch=32):
        super().__init__(sock, wm_batch=wm_batch)
        from vision_proprio import VisionProprio, SCALE
        self.vp = VisionProprio(); self.vp.load_state_dict(torch.load(vision_pt, map_location="cpu")["model"]); self.vp.cuda().eval(); self.vp_scale = SCALE.numpy()

    @torch.no_grad()
    def _advance_many(self, bs, frs):
        super()._advance_many(bs, frs)
        x = torch.from_numpy(np.ascontiguousarray(frs[:, -1, ::2, ::2])).cuda()
        y = torch.cat([self.vp(x[c:c + 256]) for c in range(0, len(x), 256)]).cpu().numpy().astype(np.float64) / self.vp_scale
        a, b_ = y[:, 3:6], y[:, 6:9]; a = a / np.linalg.norm(a, axis=1, keepdims=True); b_ = b_ - (a * b_).sum(1, keepdims=True) * a; b_ = b_ / np.linalg.norm(b_, axis=1, keepdims=True)
        Q = Rot.from_matrix(np.stack([a, b_, np.cross(a, b_)], 2))
        for j, b in enumerate(bs):
            b["P"][-1] = y[j, :3]; b["Q"][-1] = Q[j]; b["G"][-1] = y[j, 9:11]
