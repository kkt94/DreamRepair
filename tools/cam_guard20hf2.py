"""cam_guard20hf2 = cam_guard20hf + additional experiments: intermediate severities (noise20, noise40: Gaussian noise sigma 20/40 added to both views; blur3, blur5: Gaussian blur sigma 3/5 on both views) and stale wrist streams (delay3w: wrist shows 3 decisions ago; replayw: wrist loops over 3 earlier images)."""
"""cam_guard20hf = cam_guard20x unchanged (v20 rule, every constant as in the paper) + four held-out failures that were never used while designing or tuning the rule (failures outside the 15-type taxonomy): flip180 (third-person upside down: mount or driver flip flag), rot10 (third-person rotated by 10 degrees: camera knocked), packet (both views: 25% of 32x32 blocks lost to mid-gray at every decision: packet loss on a network camera), tear (third-person: rows below a random line come from 2 decisions earlier: frame tearing)."""
"""cam_guard20x = cam_guard20p (v20, any of adapter/oft/pi05) + additional experiments, all off by default: repair "simple" (cheap detector: blank, unchanged from the previous received view, or sharpness below half or above three times that of the first decision, with the same world-model drawing as replacement and immediate return); "cal" = always draw (existing); --no_m2 (no moved-pixel signal), --flat_thr (depth-0 thresholds at every chain depth), --thr_scale s (all difference thresholds x s), --onset K / --dur D (failure from decision K for D decisions, 0 = to the end), --exec_noise sigma (Gaussian noise on the executed translation/rotation commands; the world model and the logs keep the commands the policy issued). v20 + --vla pi05 (tools/pi_client.py; rule unchanged). v20 = cam_guard.py + --skip_blank 1 (content-free frames do not reset the sticky return streak), run with --act -1 --pfrac 0. FINAL RULE (2026-11-06; --photo 1 default since 21:50: chain start and still ratio in the drawing brightness/contrast, fog Spatial .85->.94, Goal .73->.88, Long .12->.60), with --vla adapter|oft (tools/patch_oft.py), --seed n (tools/patch_seed.py) and execution options --pipeline/--realtime/--timing (tools/patch_pipeline.py; defaults off change nothing): v16 (auto_eval21b) + camera re-routing. Each received view is matched against both drawn views; when the crossed assignment fits at least twice as well, the views are swapped back, so a mislabelled camera keeps its information (--route 1, default). Tested in v18: swap Object .95->.98, Spatial .75->.98. The other v18 changes (contrast-matched still ratio, low-pass fusion) were rejected: fog Object .83->.71, Spatial .83->.79; blur unchanged.
Stale now means only that the pixels the drawing moved did not move in the received image (or the image did not change at all), whatever the whole-image difference, so a replayed or delayed image with a large overall difference is still treated as stale. A camera that is already distrusted (its chain is running on drawings) is never let back by the action check or patch repair; only its own clean signals bring it back. Sharpness also has an upper bound (--sharp_hi): noise multiplies high-frequency energy many times, which the brightness-matched difference can miss on a camera whose threshold has widened. Patch selection uses the raw received image, before brightness matching, so noise or fog (every patch different) is never patch-repaired; the action check is allowed only within --actmax times the depth-zero threshold. Views flagged by sharpness or as stale are not patch-repaired, and the action check applies only to views whose difference is within --actmax times the threshold, so noise that happens to give a similar action is not kept. Sharpness signal: blur leaves average colours almost unchanged, so the image differences miss it while the VLA fails on it. The ratio of high-frequency energy (Laplacian variance) between the received view and the drawing is compared with --sharp, set from clean runs; a lower ratio flags the view like a large difference, and the action check decides. Patch-level repair: when a view is flagged but less than --pfrac of its 16x16 patches disagree with the drawing (glare, lens dirt, a hand across part of the view), only those patches are replaced and the rest stays real, for the VLA and for the chain. Patch threshold --pthr in gray levels after brightness matching. Signals are computed after matching each received view's brightness and contrast to the drawing, per channel, so fog, lighting and colour changes the VLA can read do not look like failures, while a blank view (almost no contrast) always fails. After --keep agreements in a row the kept image is trusted and the chain restarts from it, so tolerated changes like fog do not drift away, while a blackout, where actions soon differ, never gets there. The action check now decides only what the VLA sees. The chain of drawings keeps following what the image signals trust, so an image kept because the VLA tolerates it never becomes the start of the next drawing, and a blackout that looks harmless at one moment cannot enter the chain. Third stale signal, for any camera: the image barely changed from the one received before while the drawing says it should have changed (ratio below --still), so a frozen wrist camera, where every pixel moves, is caught at once. Rewind: a stale image is hard to tell from a fresh one just after the failure, while the arm has barely moved, and each stale image taken as a start loses a chunk of motion from the drawing for good. So when a stale camera is first detected, the drawing is redone from --rewind decisions back through all commands since. A distrusted camera returns only after --sticky clean decisions in a row, since one missed frozen frame resets the chain onto a wrong picture. The wrist threshold follows the longer of the two chains, since a drawn third-person input also makes the drawn wrist less exact. A camera already distrusted stays distrusted until its signals are clean; the action check only spares a camera that was trusted up to now, so it cannot let a frozen image back in. The moved-pixel threshold stops widening at --bcap times its depth-zero value. The moved-pixel signal applies to the fixed third-person camera only: in the wrist view every pixel moves, so the signal has no meaning there and its false alarms made the rule drop a working wrist camera. Stale images (whole-image difference small, moved-pixel difference large) are replaced at once, because a stale image gives a nearly right action at any moment and fails only when errors add up. The action check below applies only to images that look different overall. Third check, at the level that matters: a camera flagged by the image signals is replaced only if the replacement changes what the VLA would do. The VLA computes its action on the received image and on the image with the flagged views replaced; if those actions agree within a threshold from clean runs (--act), the received image is kept, since the VLA can read it. So fog the VLA tolerates passes, and blackout does not. Arm clean:cal3 records the action difference. Second signal added for stale images: besides the whole-image difference, compare only the pixels the drawing says should have changed since the last trusted image. An image that should show a moving arm but does not fails here even though most of it matches. Thresholds from clean runs only (--table2, arm clean:cal2 prints it). One rule for visual failures the robot is not told about. At every decision the world model draws what each camera should show, from the last trusted frame and the commands executed. If a camera's image disagrees with that drawing by more than a threshold calibrated on clean runs, the camera is not trusted at this decision and the drawing goes in; otherwise the real image goes in and the chain restarts from it. Nothing tells the rule which failure this is, or that there is one.
Failures, applied to the images only, each from decision 2 unless noted: clean; black (both cameras); black1 (third-person only); noise; freeze (third-person frozen); freeze2 (both frozen); delay3 (third-person shows 3 decisions ago); replay (third-person loops 3 decisions); blur; fog; glare (bright disc); lens (dark blobs stuck to the lens); shift (third-person image shifted 20 px); swap (views swapped); flicker (both black at every other decision); transient (both black at decisions 2-4 then fine).
Repairs. none: the image goes in. told: the setting is known, drawing replaces the affected views at every affected decision. auto: the rule above, with a threshold growing with the number of decisions since that camera was last trusted, since a longer chain drifts further from any real image (--table, from arm clean:cal). stats: the rival with no world model and no learning, a view counts as failed if it is nearly constant or identical to the view before, and the last good view is held. cal: clean images, drawings always go in, mismatch recorded by depth. An arm is <failure>:<repair>. Calibration: arm calib runs clean episodes and prints mismatch percentiles per view.
Run in vla/.venv from vla/VLA-Adapter with `activate.sh libero`. Usage: auto_eval.py --wm_ckpt <pt> --suite libero_spatial --ckpt outputs/LIBERO-Spatial-Pro --arms a,b --episodes 0-9 --out f.json [--thr 3rd,wrist] [--workers 5] [--task_ids a,b] [--resume iter dir]"""
import argparse, json, multiprocessing as mp, os, subprocess, sys, time, types
from multiprocessing.connection import Client, wait
import numpy as np, torch, cv2
from scipy.spatial.transform import Rotation as Rot
W = __import__("os").environ["DREAMREPAIR_HOME"]; V = __import__("os").environ["VLA_HOME"]; sys.path.insert(0, f"{W}/tools"); sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools")
import rii_fast
from rii_core import N_IDLE, MAX_STEPS, proprio8
from stale_eval import worker
VIEWS = {"both": [0, 1], "third": [0], "wrist": [1]}


def split(f): return f[:, :256], f[:, 256:]


def join(a, b): return np.concatenate([a, b], 1)


def corrupt(name, f, k, H, rng_seed):
    """returns the image the robot receives, and which views are truly affected at this decision"""
    a, b = split(f)
    if name == "clean" or k < 2: return f, []
    r = np.random.default_rng(rng_seed + k)
    if name == "black": return np.zeros_like(f), [0, 1]
    if name == "black1": return join(np.zeros_like(a), b), [0]
    if name == "noise": return np.clip(r.normal(127, 80, f.shape), 0, 255).astype(np.uint8), [0, 1]
    if name == "freeze": return join(split(H[2])[0], b), [0]
    if name == "freeze2": return H[2], [0, 1]
    if name == "delay3": return join(split(H[max(0, k - 3)])[0], b), [0]
    if name == "replay": return join(split(H[2 + ((k - 2) % 3)])[0], b), [0]
    if name == "blur": return join(cv2.GaussianBlur(a, (31, 31), 9), cv2.GaussianBlur(b, (31, 31), 9)), [0, 1]
    if name == "fog": return (f * 0.35 + 170).astype(np.uint8), [0, 1]
    if name == "glare":
        def g(x, c):
            m = np.zeros((256, 256), np.float32); cv2.circle(m, c, 60, 1, -1); m = cv2.GaussianBlur(m, (41, 41), 15)[..., None]; return (x * (1 - m) + 255 * m).astype(np.uint8)
        return join(g(a, (90, 130)), g(b, (150, 100))), [0, 1]
    if name == "lens":
        rs = np.random.default_rng(rng_seed)
        def g(x):
            x = x.copy()
            for _ in range(6): cv2.circle(x, (int(rs.integers(30, 226)), int(rs.integers(30, 226))), int(rs.integers(14, 30)), (20, 20, 20), -1)
            return x
        return join(g(a), g(b)), [0, 1]
    if name == "shift": return join(np.roll(a, 20, 1), b), [0]
    if name == "swap": return join(b, a), [0, 1]
    if name == "flicker": return (np.zeros_like(f), [0, 1]) if k % 2 == 0 else (f, [])
    if name == "transient": return (np.zeros_like(f), [0, 1]) if 2 <= k <= 4 else (f, [])
    if name in ("noise20", "noise40"): sg = int(name[5:]); return np.clip(f.astype(np.float32) + r.normal(0, sg, f.shape), 0, 255).astype(np.uint8), [0, 1]
    if name in ("blur3", "blur5"): sg = int(name[4:]); return join(cv2.GaussianBlur(a, (0, 0), sg), cv2.GaussianBlur(b, (0, 0), sg)), [0, 1]
    if name == "delay3w": return join(a, split(H[max(0, k - 3)])[1]), [1]
    if name == "replayw": return join(a, split(H[2 + ((k - 2) % 3)])[1]), [1]
    if name == "flip180": return join(a[::-1, ::-1].copy(), b), [0]
    if name == "rot10": return join(cv2.warpAffine(a, cv2.getRotationMatrix2D((128, 128), 10, 1.0), (256, 256), borderMode=cv2.BORDER_REPLICATE), b), [0, ]
    if name == "packet":
        def g(x):
            x = x.copy(); m = r.random((8, 8)) < 0.25
            for i, j in zip(*np.nonzero(m)): x[32 * i:32 * i + 32, 32 * j:32 * j + 32] = 128
            return x
        return join(g(a), g(b)), [0, 1]
    if name == "tear":
        y = int(r.integers(64, 192)); old = split(H[max(0, k - 2)])[0]; t = a.copy(); t[y:] = old[y:]; return join(t, b), [0]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--wm_ckpt", "--suite", "--ckpt", "--arms", "--out"): ap.add_argument(a, required=True)
    ap.add_argument("--skip_blank", type=int, default=1); ap.add_argument("--episodes", default="0-9"); ap.add_argument("--thr", default="20,20"); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--task_ids", default=""); ap.add_argument("--resume", default=""); ap.add_argument("--table", default=""); ap.add_argument("--table2", default=""); ap.add_argument("--act", type=float, default=-1.0); ap.add_argument("--bcap", type=float, default=1.34); ap.add_argument("--sticky", type=int, default=3); ap.add_argument("--rewind", type=int, default=3); ap.add_argument("--still", type=float, default=0.15); ap.add_argument("--keep", type=int, default=3); ap.add_argument("--pthr", type=float, default=45.0); ap.add_argument("--sharp", default="0,0"); ap.add_argument("--actmax", type=float, default=3.0); ap.add_argument("--sharp_hi", type=float, default=3.0); ap.add_argument("--pfrac", type=float, default=0.5); ap.add_argument("--route", type=int, default=1); ap.add_argument("--photo", type=int, default=1); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--vla", default="adapter", choices=["adapter", "oft", "pi05"]); ap.add_argument("--pi_servers", type=int, default=4); ap.add_argument("--oft_ckpt", default=""); ap.add_argument("--pipeline", type=int, default=0); ap.add_argument("--realtime", type=float, default=0.0); ap.add_argument("--timing", type=int, default=0); ap.add_argument("--no_m2", type=int, default=0); ap.add_argument("--flat_thr", type=int, default=0); ap.add_argument("--thr_scale", type=float, default=1.0); ap.add_argument("--thr2_scale", type=float, default=-1.0); ap.add_argument("--onset", type=int, default=2); ap.add_argument("--dur", type=int, default=0); ap.add_argument("--exec_noise", type=float, default=0.0); args = ap.parse_args(); assert not os.path.exists(args.out); rii_fast.install(); thr = [float(x) for x in args.thr.split(",")]; table = json.load(open(args.table)) if args.table else None; table2 = json.load(open(args.table2)) if args.table2 else None; lookup2 = lambda v, d: (1e9 if args.no_m2 else (args.thr2_scale if args.thr2_scale > 0 else args.thr_scale) * (min(args.bcap * table2[str(v)][0], table2[str(v)][0 if args.flat_thr else min(d, len(table2[str(v)]) - 1)])) if (table2 and v == 0) else 1e9); lookup = lambda v, d: args.thr_scale * (table[str(v)][0 if args.flat_thr else min(d, len(table[str(v)]) - 1)] if table else thr[v])
    from libero.libero import benchmark
    from rl_vla import Policy
    from oft_client import OFTPolicy
    from pi_client import PIPolicy
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    from experiments.robot.openvla_utils import resize_image_for_policy
    B = benchmark.get_benchmark_dict()[args.suite](); ids = [int(x) for x in args.task_ids.split(",")] if args.task_ids else list(range(B.n_tasks)); lo, hi = map(int, args.episodes.split("-")); jobs = [dict(task_id=t, episode=e, lang=B.get_task(t).language) for t in ids for e in range(lo, hi + 1)]; ctx = mp.get_context("spawn"); cos = f"{W}/third_party/cosmos-predict2.5"; sock = f"/tmp/vla_rl_wm_auto_{os.getpid()}.sock"; env = dict(os.environ, HF_HOME=f"{V}/hf_cache", IMAGINAIRE_OUTPUT_ROOT=f"{W}/log/cosmos_out", WANDB_MODE="disabled"); env.pop("PYTHONPATH", None); srv = None if not any(x.partition(":")[2] not in ("none", "stats", "") for x in args.arms.split(",")) else subprocess.Popen([f"{cos}/.venv/bin/python", f"{W}/tools/wm_server.py", sock, args.wm_ckpt, "dmd2_libero_cmd2v_2b_256", "cosmos_predict2/_src/interactive/configs/registry_predict2p5.py", "4", "32"], cwd=cos, env=env, stdout=open(args.out + ".wm.log", "x"), stderr=subprocess.STDOUT)
    use_wm = any(x.partition(":")[2] not in ("none", "stats", "") for x in args.arms.split(","))
    while use_wm and not os.path.exists(sock):
        assert srv.poll() is None, "server died"; time.sleep(5)
    wm = Client(sock, family="AF_UNIX") if use_wm else None; conns = []
    for _ in range(args.workers):
        a, b = ctx.Pipe(); ctx.Process(target=worker, args=(b, args.suite), daemon=True).start(); conns.append(a)
    pol = Policy(types.SimpleNamespace(ckpt=args.ckpt, suite=args.suite, seed=0, resume_iter_dir=args.resume or None, lora_rank=32, master_fp32=1, freeze_head=False, lr=5e-6)) if args.vla == "adapter" else OFTPolicy(args.suite, log=args.out + ".oft.log", ckpt=args.oft_ckpt or None) if args.vla == "oft" else PIPolicy(args.suite, log=args.out + ".pi.log", n_servers=args.pi_servers); to_cmd = lambda x: np.stack([invert_gripper_action(normalize_gripper_action(np.asarray(v, np.float64), binarize=True)) for v in pol.unnormalize(x)]); full = MAX_STEPS[args.suite] + N_IDLE; dec = 0; out = {}; XR = np.random.default_rng(12345 + args.seed)
    for arm in args.arms.split(","):
        name, _, repair = arm.partition(":"); todo = list(enumerate(jobs)); live = {}; res = {}; ready = {}; pend = set(); t0 = time.time(); M = [[], []]; M2 = [[], []]; tp = fp = fn = tn = 0; D = {}; AD = []; kept = [0, 0]; rew = 0; RAT = [[], []]; PF = []; RT = [0]; PL = None; TS = {}; TL = {"lat": [], "wm": [], "rule": [], "vla": []}; SH = [[], []]

        def launch(w):
            if todo: i, j = todo.pop(0); live[w] = dict(i=i, j=j, t=N_IDLE, k=0, H=[], last=None, cmd=None, depth=[0, 0], prev=None, good=None, clean=[0, 0], hist=[], recv=None, agree=0, sd=[0, 0]); conns[w].send(("start", dict(task_id=j["task_id"], episode=j["episode"]))); pend.add(w)

        for w in range(len(conns)): launch(w)
        while live:
            for c in (wait([conns[w] for w in pend]) if pend else []):
                w = conns.index(c); pend.discard(w); p = c.recv(); b = live[w]
                if args.realtime > 0 and w in TS:
                    _el = time.time() - TS[w][0]
                    if _el < TS[w][1] * args.realtime: time.sleep(TS[w][1] * args.realtime - _el)
                if p["done"] or b["t"] >= full: res[b["i"]] = bool(p["done"]); del live[w]; launch(w)
                else: ready[w] = p
            if pend or not ready: continue
            Ws = list(ready); view = {}; rec = {}; _ta = time.time()
            for w in Ws:
                b = live[w]; b["H"].append(ready[w]["frame"]); rec[w], b["bad"] = (ready[w]["frame"], []) if (b["k"] < args.onset or (args.dur > 0 and b["k"] >= args.onset + args.dur)) else corrupt(name, ready[w]["frame"], b["k"] - (args.onset - 2), b["H"][args.onset - 2:], 7000 * b["i"] + 1 + 1000003 * args.seed)
            need = [w for w in Ws if repair in ("told", "auto", "cal", "cal2", "cal3", "simple") and live[w]["last"] is not None] if repair else []
            draw = {}; _tw = time.time()
            if PL is not None:
                o = wm.recv()
                if isinstance(o, tuple): print(o[1]); sys.exit(1)
                for q, (w, i_) in zip(o, PL):
                    if w in need and live[w]["i"] == i_: draw[w] = q[-1]
                PL = None
            if need and any(w not in draw for w in need):
                need = [w for w in need if w not in draw]
                o = (wm.send(("step", np.stack([live[w]["last"] for w in need]), np.stack([live[w]["cmd"] for w in need]).astype(np.float32), (dec + 7919 * args.seed) % 100000)), wm.recv())[1]; dec += 1
                if isinstance(o, tuple): print(o[1]); sys.exit(1)
                for q, w in zip(o, need): draw[w] = q[-1]
            _tr = time.time(); TL["wm"].append(_tr - _tw)
            for w in Ws:
                b = live[w]; f = rec[w]
                if w in draw:
                    a0, b0 = split(f); a1, b1 = split(draw[w])
                    def match(x, y):
                        x = x.astype(np.float32); y = y.astype(np.float32); sx = x.std((0, 1), keepdims=True); return np.where(sx < 3, 0.0, (x - x.mean((0, 1), keepdims=True)) / np.maximum(sx, 3) * y.std((0, 1), keepdims=True) + y.mean((0, 1), keepdims=True))
                    if repair == "auto" and args.route:
                        st_ = float(np.abs(match(a0, a1) - a1).mean() + np.abs(match(b0, b1) - b1).mean()); cr_ = float(np.abs(match(b0, a1) - a1).mean() + np.abs(match(a0, b1) - b1).mean())
                        if cr_ < 0.5 * st_: a0, b0 = b0, a0; f = join(a0, b0); RT[0] += 1
                    an, bn = match(a0, a1), match(b0, b1); mm = [float(np.abs(an - a1).mean()), float(np.abs(bn - b1).mean())]; M[0].append(mm[0]); M[1].append(mm[1])
                    lv = lambda x: float(cv2.Laplacian(cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()); sh = [lv(np.clip(an, 0, 255)) / max(lv(a1), 1.0), lv(np.clip(bn, 0, 255)) / max(lv(b1), 1.0)]; SH[0].append(sh[0]); SH[1].append(sh[1])
                    def moved(x_obs, x_draw, x_last):
                        ch = np.abs(x_draw.astype(np.float32) - x_last).mean(-1) > 25
                        return float(np.abs(x_obs.astype(np.float32) - x_draw).mean(-1)[ch].mean()) if ch.sum() > 200 else 0.0
                    la, lb = split(b["last"]); m2 = [moved(an, a1, la), moved(bn, b1, lb)]; M2[0].append(m2[0]); M2[1].append(m2[1])
                    depth0 = list(b["depth"])
                    if repair == "told": use = [not (v in b["bad"]) for v in (0, 1)]
                    elif repair == "cal":
                        use = [False, False]; D.setdefault(b["depth"][0], [[], []]); D[b["depth"][0]][0].append(mm[0]); D[b["depth"][0]][1].append(mm[1])
                    elif repair in ("cal2", "cal3"):
                        use = [True, True]
                    elif repair == "simple":  # cheap detector, no world-model reference: blank / unchanged / blurred relative to the first decision
                        lv0 = lambda x: float(cv2.Laplacian(cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
                        cur = [a0, b0]; pv = b.get("sprev"); rf = b.setdefault("sref", [max(lv0(x), 1.0) for x in split(b["H"][1] if len(b["H"]) > 1 else b["H"][0])])
                        use = [not (float(cur[v].std()) < 3 or (pv is not None and float(np.abs(cur[v].astype(np.float32) - pv[v]).mean()) < 0.5) or lv0(cur[v]) < 0.5 * rf[v] or lv0(cur[v]) > 3.0 * rf[v]) for v in (0, 1)]
                        b["sprev"] = [x.astype(np.float32) for x in cur]
                    else:
                        blank_ = [float(a0.std()) < 3, float(b0.std()) < 3]
                        dm = max(b["depth"]); use = [mm[0] <= lookup(0, b["depth"][0]) and m2[0] <= lookup2(0, b["depth"][0]), mm[1] <= lookup(1, dm) and m2[1] <= lookup2(1, dm)]
                        for v in (0, 1):
                            if args.skip_blank and blank_[v]: use[v] = False  # a frame with no content is a dropout: never used, and it neither confirms nor breaks the streak
                            elif b["depth"][v] > 0:
                                b["clean"][v] = b["clean"][v] + 1 if use[v] else 0
                                if b["clean"][v] < args.sticky: use[v] = False
                            else: b["clean"][v] = (args.sticky if use[v] else 0) if args.skip_blank else 0  # a trusted camera stays in good standing through dropouts
                    b["depth"] = [0 if use[v] else b["depth"][v] + 1 for v in (0, 1)]
                    for v in (0, 1):
                        if v in b["bad"]:
                            if use[v]: fn += 1
                            else: tp += 1
                        elif use[v]: tn += 1
                        else: fp += 1
                    shf = [False, False]
                    if repair == "auto":
                        for v in (0, 1):
                            if sh[v] < float(args.sharp.split(",")[v]) or sh[v] > args.sharp_hi: use[v] = False; shf[v] = True
                    stale = [m2[v] > lookup2(v, depth0[v]) for v in (0, 1)] if repair == "auto" else [False, False]
                    if repair in ("auto", "cal2") and b["recv"] is not None:
                        pr_a, pr_b = split(b["recv"]); la_, lb_ = split(b["last"]); da = [float(np.abs(a1.astype(np.float32) - la_).mean()), float(np.abs(b1.astype(np.float32) - lb_).mean())]; ob = [float(np.abs(an - match(pr_a, a1)).mean()), float(np.abs(bn - match(pr_b, b1)).mean())] if args.photo else [float(np.abs(a0.astype(np.float32) - pr_a).mean()), float(np.abs(b0.astype(np.float32) - pr_b).mean())]
                        for v in (0, 1):
                            if da[v] > 2.0:
                                r_ = ob[v] / da[v]; RAT[v].append(r_)
                                if repair == "auto" and r_ < args.still: stale[v] = True; use[v] = False
                    b["recv"] = f
                    for v in (0, 1):
                        b["sd"][v] = args.sticky if stale[v] else max(0, b["sd"][v] - 1)
                    flagged_new = [not use[v] and not stale[v] and depth0[v] == 0 and b["sd"][v] == 0 and mm[v] <= args.actmax * lookup(v, 0) for v in (0, 1)]; chain_use = list(use)
                    if (repair == "auto" and args.act >= 0 and any(flagged_new) and not any(stale)) or repair == "cal3":
                        cand = join(a0 if use[0] else a1, b0 if use[1] else b1) if repair != "cal3" else draw[w]; pr1 = pol.norm_proprio(proprio8(ready[w]["P"], Rot.from_quat(ready[w]["Q"]), ready[w]["G"]))[None]; pv2 = torch.stack([pol.pixel_values(resize_image_for_policy(x[:, :256], 224), resize_image_for_policy(x[:, 256:], 224)) for x in (f, cand)])
                        with torch.inference_mode(): mm_ = pol.mean(b["j"]["lang"], pv2, np.repeat(pr1, 2, 0)).float()
                        ad = float(((mm_[0] - mm_[1]) ** 2).mean()); AD.append(ad)
                        if repair == "auto" and ad <= args.act:
                            use = [use[v] or flagged_new[v] for v in (0, 1)]; kept[0] += 1; b["agree"] += 1
                            if b["agree"] >= args.keep: chain_use = list(use)
                        else: b["agree"] = 0
                        kept[1] += 1
                    b["depth"] = [0 if chain_use[v] else depth0[v] + 1 for v in (0, 1)]
                    if repair == "auto" and args.rewind > 0 and any(stale[v] and depth0[v] == 0 and not use[v] for v in (0, 1)) and len(b["hist"]) >= args.rewind:
                        fr = b["hist"][-args.rewind][0]
                        for _, c_ in b["hist"][-args.rewind:]:
                            o_ = (wm.send(("step", fr[None], c_[None].astype(np.float32), (dec + 7919 * args.seed) % 100000)), wm.recv())[1]; dec += 1
                            if isinstance(o_, tuple): print(o_[1]); sys.exit(1)
                            fr = o_[0][-1]
                        a1, b1 = split(fr); rew += 1
                    pa = [a0, b0]
                    if repair == "auto":
                        for v, (xn, xd, xr) in enumerate(((an, a1, a0), (bn, b1, b0))):
                            if use[v] and chain_use[v]: continue
                            pm = np.abs(xr.astype(np.float32) - xd).mean(-1).reshape(16, 16, 16, 16).mean((1, 3)) > args.pthr; fr_ = float(pm.mean())
                            if 0 < fr_ < args.pfrac and not stale[v] and not shf[v] and depth0[v] == 0 and b["sd"][v] == 0:
                                mk = np.kron(pm, np.ones((16, 16), bool)); x = xr.copy(); x[mk] = xd[mk]; pa[v] = x; use[v] = True; chain_use[v] = True; PF.append(fr_)
                    b["depth"] = [0 if chain_use[v] else depth0[v] + 1 for v in (0, 1)]
                    b["chain"] = join(pa[0] if chain_use[0] else a1, pa[1] if chain_use[1] else b1)
                    if args.photo: b["chain"] = join(np.clip(match(pa[0], a1), 0, 255).astype(np.uint8) if chain_use[0] else a1, np.clip(match(pa[1], b1), 0, 255).astype(np.uint8) if chain_use[1] else b1)
                    f = join(pa[0] if use[0] else a1, pa[1] if use[1] else b1)
                if repair == "stats":
                    a0, b0 = split(f); pa, pb = split(b["prev"]) if b["prev"] is not None else (None, None); ga, gb = split(b["good"]) if b["good"] is not None else (a0, b0)
                    fail = lambda x, y: x.std() < 3 or (y is not None and np.array_equal(x, y)); fa, fb = fail(a0, pa), fail(b0, pb); b["prev"] = f; f = join(ga if fa else a0, gb if fb else b0); b["good"] = f
                view[w] = f; b["last"] = b.get("chain", f) if w in draw else f; b["chain"] = None
                b["hist_f"] = f
            _tv = time.time(); TL["rule"].append(_tv - _tr)
            G = {}
            for w in Ws: G.setdefault(live[w]["j"]["lang"], []).append(w)
            for L_, ws in G.items():
                for c in range(0, len(ws), 16):
                    ww = ws[c:c + 16]; pv = torch.stack([pol.pixel_values(resize_image_for_policy(view[w][:, :256], 224), resize_image_for_policy(view[w][:, 256:], 224)) for w in ww]); pr = np.stack([pol.norm_proprio(proprio8(ready[w]["P"], Rot.from_quat(ready[w]["Q"]), ready[w]["G"])) for w in ww])
                    with torch.inference_mode(): mu = pol.mean(L_, pv, pr).float().cpu().numpy()
                    for w, m in zip(ww, mu):
                        b = live[w]; n = min(8, full - b["t"]); b["cmd"] = to_cmd(m); b["hist"].append((b["hist_f"], b["cmd"])); b["hist"] = b["hist"][-8:]; b["k"] += 1; b["t"] += n; conns[w].send(("chunk", (lambda c: (np.concatenate([c[:, :6] + np.random.default_rng(99991 * b["i"] + 7 * b["k"] + args.seed).normal(0, args.exec_noise, c[:, :6].shape), c[:, 6:]], 1) if args.exec_noise > 0 else c))(np.array(b["cmd"][:n], np.float64)))); pend.add(w); TS[w] = (time.time(), n)
            _te = time.time(); TL["vla"].append(_te - _tv); TL["lat"].append(_te - _ta)
            if args.pipeline and repair in ("auto", "told") and Ws:
                PL = [(w, live[w]["i"]) for w in Ws if w in live]
                if PL: wm.send(("step", np.stack([live[w]["last"] for w, _ in PL]), np.stack([live[w]["cmd"] for w, _ in PL]).astype(np.float32), (dec + 7919 * args.seed) % 100000)); dec += 1
                else: PL = None
            ready.clear()
        if PL is not None: wm.recv(); PL = None
        r = np.array([res[i] for i in range(len(jobs))]); out[arm] = r.tolist(); msg = f"{arm}: {r.mean():.3f} on {len(r)}; {(time.time() - t0) / 60:.1f} min"
        if M[0]: msg += f"; mismatch third p50 {np.median(M[0]):.1f} p95 {np.percentile(M[0], 95):.1f} p99 {np.percentile(M[0], 99):.1f}, wrist p50 {np.median(M[1]):.1f} p95 {np.percentile(M[1], 95):.1f} p99 {np.percentile(M[1], 99):.1f}"
        if AD: msg += f"; action diff p50 {np.median(AD):.4f} p95 {np.percentile(AD, 95):.4f} p99 {np.percentile(AD, 99):.4f}; flagged then kept {kept[0]}/{kept[1]}"
        if M2[0]: msg += f"; moved-pixel third p50 {np.median(M2[0]):.1f} p95 {np.percentile(M2[0], 95):.1f} p99 {np.percentile(M2[0], 99):.1f}, wrist p50 {np.median(M2[1]):.1f} p95 {np.percentile(M2[1], 95):.1f} p99 {np.percentile(M2[1], 99):.1f}"
        if rew: msg += f"; rewinds {rew}"
        if SH[0]: msg += f"; sharp ratio third p1 {np.percentile(SH[0], 1):.2f} p50 {np.median(SH[0]):.2f}, wrist p1 {np.percentile(SH[1], 1):.2f} p50 {np.median(SH[1]):.2f}"
        if PF: msg += f"; patch repairs {len(PF)}, area p50 {np.median(PF):.2f}"
        if RT[0]: msg += f"; views re-routed {RT[0]}"
        if args.timing and TL["lat"]:
            L_ = np.array(TL["lat"]) * 1000; msg += f"; decision latency ms mean {L_.mean():.0f} p50 {np.median(L_):.0f} p95 {np.percentile(L_, 95):.0f} (world-model wait {np.mean(TL['wm']) * 1000:.0f}, rule {np.mean(TL['rule']) * 1000:.0f}, VLA {np.mean(TL['vla']) * 1000:.0f}), pipeline {args.pipeline}, realtime {args.realtime}"
        if RAT[0]: msg += f"; still ratio third p1 {np.percentile(RAT[0], 1):.2f} p50 {np.median(RAT[0]):.2f}, wrist p1 {np.percentile(RAT[1], 1):.2f} p50 {np.median(RAT[1]):.2f}"
        if repair == "auto": msg += f"; distrusted bad {tp}/{tp + fn}, distrusted good {fp}/{fp + tn}"
        if D:
            tb = {str(v): [float(np.percentile(D[d][v], 99)) for d in sorted(D) if len(D[d][v]) >= 30] for v in (0, 1)}; json.dump(tb, open(args.out[:-5] + "_table.json", "w")); msg += "; p99 by depth third " + str([round(x, 1) for x in tb["0"]][:16]) + " wrist " + str([round(x, 1) for x in tb["1"]][:16])
        print(msg, flush=True); json.dump(out, open(args.out + ".tmp", "w"))
    os.rename(args.out + ".tmp", args.out); [c.send(("close", None)) for c in conns]; (wm.send(("close",)), srv.wait(timeout=60)) if wm is not None else None; print("DONE", flush=True)


if __name__ == "__main__":
    main()
