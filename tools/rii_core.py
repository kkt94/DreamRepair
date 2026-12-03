"""Rewind in imagination (RII): the pieces shared by the probe and the RL loop.

StartBank   start states from recorded VLA rollouts (real frames, proprio, the command into the state); any recorded
            time can be a start, which a real robot cannot rewind to but a world model can.
Imaginer    batched branches in the two-view world model (tools/wm_server.py): the policy reads the generated views
            and the proprio of tools/proprio_dyn.py; a branch succeeds when the success judge (tools/success_judge.py)
            fires on a generated frame. Groups keep a fixed batch layout until all their branches are done, so twin
            branches (same group position in the twin call) share the world-model noise row; policy noise is drawn per
            (seed, branch, chunk), so a twin shares every policy draw except its first chunk.
ppo_update  PPO-clipped Gaussian surrogate per action element with a per-sample advantage (rl_vla.update's loss with
            sample-level instead of episode-level advantages).
Runs in vla/.venv (VLA-Adapter); the world model is reached over the socket."""
import collections, glob, json, os, sys, time
from multiprocessing.connection import Client
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rot

W = __import__("os").environ["DREAMREPAIR_HOME"]; V = __import__("os").environ["VLA_HOME"]
sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools"); sys.path.insert(0, f"{W}/tools")
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
N_IDLE = 10


def noise(seed, branch, chunk, shape, sig):
    g = torch.Generator().manual_seed((seed * 1_000_003 + branch * 7_919 + chunk) % (2 ** 63))
    return sig * torch.randn(shape, generator=g)


def proprio8(pos, R, grip):
    from robosuite.utils.transform_utils import quat2axisangle
    return np.concatenate([pos, quat2axisangle(R.as_quat()), grip]).astype(np.float64)


class StartBank:
    """Recorded rollouts of one suite; split 'train' / 'val' as rec2_to_cosmos.py (every 10th episode is val)."""

    def __init__(self, suite, split="train"):
        self.suite, self.eps = suite, []
        n = 0
        for jf in sorted(glob.glob(f"{W}/data/rollouts_rec2/{suite}/rec2/*.json")):
            base = jf[:-5]
            if not os.path.exists(base + "_full.mp4"): continue
            sp = "val" if n % 10 == 0 else "train"; n += 1
            if sp != split or not os.path.exists(f"{W}/data/rollouts_rec2/{suite}/views/{os.path.basename(base)}_1.mp4"): continue
            j = json.load(open(jf))
            self.eps.append({"base": base, "task_id": j["task_id"], "lang": j["language"], "success": bool(j["success"]), "len": len(j["steps"])})
        self._cache = {}

    def state(self, e, t):
        """start dict for episode index e at env step t (t >= 1)"""
        import vid_io as mediapy
        ep = self.eps[e]; b = ep["base"]
        if b not in self._cache:
            if len(self._cache) > 64: self._cache.pop(next(iter(self._cache)))
            vd = f"{W}/data/rollouts_rec2/{self.suite}/views/{os.path.basename(b)}"
            self._cache[b] = (mediapy.read_video(vd + "_0.mp4"), mediapy.read_video(vd + "_1.mp4"), json.load(open(b + ".json"))["steps"])
        v0, v1, st = self._cache[b]
        return {"e": e, "t": t, "lang": ep["lang"], "task_id": ep["task_id"], "frame": np.concatenate([v0[t], v1[t]], 1),
                "P": [np.array(st[t - 1]["pos"]), np.array(st[t]["pos"])], "Q": [Rot.from_quat(st[t - 1]["quat"]), Rot.from_quat(st[t]["quat"])],
                "G": [np.array(st[t - 1]["grip"], float), np.array(st[t]["grip"], float)],
                "prev_cmd": np.array(st[t]["action"] if st[t]["action"] is not None else [0] * 6 + [-1], float),
                "budget": MAX_STEPS[self.suite] + N_IDLE - t}


class Imaginer:
    def __init__(self, sock, judge_thr=0.5):
        from proprio_dyn import Dyn
        from success_judge import Judge, norm_lang
        self.dyn = Dyn(); self.dyn.load_state_dict(torch.load(f"{W}/data/proprio_dyn.pt", map_location="cpu")); self.dyn.eval()
        jd = torch.load(os.environ.get("JUDGE_PT", f"{W}/data/success_judge.pt"), map_location="cpu")
        self.judge = Judge(len(jd["tasks"])); self.judge.load_state_dict(jd["model"]); self.judge.eval()
        self.tix = {t: i for i, t in enumerate(jd["tasks"])}; self.thr = judge_thr; self.norm_lang = norm_lang
        self.wm = Client(sock, family="AF_UNIX"); self.wm.send(("info",)); self.K = self.wm.recv()["K"]
        assert self.K == 8, self.K
        self.calls = 0; self.wm_seconds = 0.0

    def _wm(self, frames, cmds, seed):
        t = time.time(); self.wm.send(("step", frames, cmds.astype(np.float32), seed)); out = self.wm.recv()
        if isinstance(out, tuple): raise RuntimeError(out[1])
        self.calls += 1; self.wm_seconds += time.time() - t
        return out

    @torch.no_grad()
    def _advance(self, b, fr):
        for h in range(8):
            x = np.concatenate([(b["P"][-1] - b["P"][-2]) * 100, (b["Q"][-2].inv() * b["Q"][-1]).as_rotvec() * 10,
                                b["Q"][-1].as_matrix()[:, :2].T.ravel(), b["G"][-1] * 25, b["cmd"][h], b["prev_cmd"]])
            y = self.dyn(torch.tensor(x, dtype=torch.float32)[None])[0].double().numpy()
            b["P"] = [b["P"][-1], b["P"][-1] + y[:3] / 100]; b["Q"] = [b["Q"][-1], b["Q"][-1] * Rot.from_rotvec(y[3:6] / 10)]
            b["G"] = [b["G"][-1], y[6:8] / 25]; b["prev_cmd"] = b["cmd"][h]
        p = torch.sigmoid(self.judge(torch.from_numpy(np.ascontiguousarray(fr[:, ::2, ::2])), torch.full((8,), self.tix[self.norm_lang(b["lang"])]))).numpy()
        b["frame"] = fr[-1]; b["used"] += 8
        if b["video"] is not None: b["video"] += list(fr)
        if (p > self.thr).any(): b["done"] = b["success"] = True
        elif b["used"] >= b["budget"]: b["done"] = True

    def rollout(self, policy, starts, G, sig, seed, twin=False, record=True, max_chunks=None, wm_seed=0, videos=0):
        """G branches per start (and, if twin, G twins). Returns the branch list: each has start index 'i', 'k',
        'twin', 'success', 'chunks' and, if record, 'samples' (pv, proprio, mu_old, a, chunk, lang)."""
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
                by_lang = collections.defaultdict(list)
                for j in live: by_lang[side[j]["lang"]].append(j)
                for lang, js in by_lang.items():
                    bs = [side[j] for j in js]
                    pv = torch.stack([policy.pixel_values(resize_image_for_policy(b["frame"][:, :256], 224), resize_image_for_policy(b["frame"][:, 256:], 224)) for b in bs])
                    pr = np.stack([policy.norm_proprio(proprio8(b["P"][-1], b["Q"][-1], b["G"][-1])) for b in bs])
                    with torch.inference_mode():
                        mu = torch.cat([policy.mean(lang, pv[c:c + 32], pr[c:c + 32]) for c in range(0, len(bs), 32)]).cpu()
                    for j, b, m in zip(js, bs, mu):
                        br_id = b["i"] * 1000 + b["k"] + (500 if (b["twin"] and b["chunks"] == 0) else 0)
                        a = m + noise(seed, br_id, b["chunks"], m.shape, sig)
                        b["cmd"] = np.stack([invert_gripper_action(normalize_gripper_action(np.asarray(x, np.float64), binarize=True))
                                             for x in policy.unnormalize(a.numpy())])
                        cmds[j] = b["cmd"]
                        if record:
                            b["samples"].append({"pv": pv[bs.index(b)], "proprio": pr[bs.index(b)], "mu_old": m.numpy().astype(np.float32),
                                                 "a": a.numpy().astype(np.float32), "chunk": b["chunks"], "lang": lang, "n_exec": 8})
                frames = np.stack([b["frame"] for b in side])
                out = self._wm(frames, cmds, wm_seed * 100_003 + step)           # same seed for both sides: twins share rows
                for j in live: side[j]["chunks"] += 1; self._advance(side[j], out[j])
            step += 1
        return orig + tw


def ppo_update(policy, samples, sig, clip=(0.2, 0.28), micro=16, epochs=1, max_grad_norm=1.0, samples_per_step=64, seed=0):
    """samples: list of dicts with pv, proprio, mu_old, a, lang, n_exec and 'A' (advantage). Token-mean loss."""
    sig = torch.as_tensor(sig, dtype=torch.float32, device=policy.device)
    samples = [s for s in samples if abs(s["A"]) > 1e-12]
    m = collections.defaultdict(list)
    if not samples: return {"n_samples": 0}
    rng = np.random.default_rng(seed); steps = 0
    for ep in range(epochs):
        order = rng.permutation(len(samples)); by_lang, mbs = collections.defaultdict(list), []
        for k in order:
            by_lang[samples[k]["lang"]].append(k)
            if len(by_lang[samples[k]["lang"]]) == micro: mbs.append(by_lang.pop(samples[k]["lang"]))
        mbs += [v for v in by_lang.values() if v]; rng.shuffle(mbs)
        policy.opt.zero_grad(set_to_none=True); acc = 0
        for mb in mbs:
            S = [samples[k] for k in mb]
            mu = policy.mean(S[0]["lang"], torch.stack([s["pv"] for s in S]), np.stack([s["proprio"] for s in S]))
            a = torch.as_tensor(np.stack([s["a"] for s in S]), device=policy.device)
            mo = torch.as_tensor(np.stack([s["mu_old"] for s in S]), device=policy.device)
            A = torch.tensor([s["A"] for s in S], device=policy.device, dtype=torch.float32)[:, None, None]
            lr_ = ((-0.5 * ((a - mu) / sig) ** 2) - (-0.5 * ((a - mo) / sig) ** 2)).clamp(-20, 20); ratio = lr_.exp()
            surr = torch.minimum(ratio * A, ratio.clamp(1 - clip[0], 1 + clip[1]) * A)
            loss = -surr.mean()
            (loss * len(mb) / samples_per_step).backward(); acc += len(mb)
            with torch.no_grad():
                m["loss"].append(loss.item()); m["clipfrac"].append(((ratio - 1).abs() > clip[0]).float().mean().item())
                m["approx_kl"].append(((ratio - 1) - lr_).mean().item()); m["mu_shift"].append((mu - mo).abs().mean().item())
            if acc >= samples_per_step:
                m["grad_norm"].append(float(torch.nn.utils.clip_grad_norm_(policy.params, max_grad_norm)))
                policy.opt.step(); policy.opt.zero_grad(set_to_none=True); acc = 0; steps += 1
        if acc > 0:
            m["grad_norm"].append(float(torch.nn.utils.clip_grad_norm_(policy.params, max_grad_norm)))
            policy.opt.step(); policy.opt.zero_grad(set_to_none=True); steps += 1
    out = {k: float(np.mean(v)) for k, v in m.items()}; out.update(n_samples=len(samples), opt_steps=steps)
    return out
