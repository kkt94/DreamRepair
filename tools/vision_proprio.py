"""Reads the policy's proprio from the two-view frame, so an imagined rollout's proprio cannot drift away from its images the way
the open-loop model of proprio_dyn.py does (median error 160 mm by t = 122 and blow-ups in closed loop, log/diag_closed_loop).
Small CNN on 128 x 256 frames -> position, 6-d rotation, 2 gripper fingers. Trained on real frames of the perturbed rollouts
(episodes >= 10) and the Spatial Robot Initial States rollouts; test on perturbed episodes < 10, on real frames and on the
fine-tuned teacher's generated frames (log/wm_bias_gate/eval_after).
Usage (vla/.venv, from tools/): vision_proprio.py <out.pt> [steps]"""
import glob, json, os, re, sys
import numpy as np, torch, torch.nn as nn
from scipy.spatial.transform import Rotation as Rot
W = __import__("os").environ["DREAMREPAIR_HOME"]; sys.path.insert(0, f"{W}/tools")
import vid_io as mediapy
SCALE = torch.tensor([10.0] * 3 + [1.0] * 6 + [25.0] * 2)


class VisionProprio(nn.Module):
    def __init__(s, d=48):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())
        s.enc = nn.Sequential(c(3, d), c(d, d), c(d, 2 * d), c(2 * d, 4 * d), c(4 * d, 4 * d)); s.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * d * 4 * 8, 512), nn.GELU(), nn.Linear(512, 11))

    def forward(s, x):
        return s.head(s.enc(x.permute(0, 3, 1, 2).float() / 127.5 - 1))


def target(st):
    pos = np.array([s["pos"] for s in st]); R = Rot.from_quat(np.array([s["quat"] for s in st])).as_matrix()[:, :, :2].transpose(0, 2, 1).reshape(len(st), -1)
    return np.concatenate([pos, R, np.array([s["grip"] for s in st], float)], 1).astype(np.float32)


def load(root, keep):
    F, Y = [], []
    for jf in sorted(glob.glob(f"{root}/rec2/*.json")):
        b = os.path.basename(jf[:-5])
        if not keep(int(re.search(r"_ep(\d+)$", b).group(1))) or not os.path.exists(f"{root}/views/{b}_1.mp4"): continue
        v = np.concatenate([mediapy.read_video(f"{root}/views/{b}_{c}.mp4") for c in (0, 1)], 2)[:, ::2, ::2]; y = target(json.load(open(jf))["steps"]); n = min(len(v), len(y)); F.append(np.ascontiguousarray(v[:n])); Y.append(y[:n])
    return F, Y


if __name__ == "__main__":
    out = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 6000; assert not os.path.exists(out), out
    torch.set_num_threads(2); torch.manual_seed(0); rng = np.random.default_rng(0)
    B = os.environ.get("VP_TARGET", f"{W}/data/rollouts_bias/libero_spatial")      # target rollouts, and clean rollouts of the same suite
    Ftr, Ytr = load(B, lambda e: e >= 10); F2, Y2 = load(os.environ.get("VP_CLEAN", f"{W}/data/rollouts_rec2/libero_spatial"), lambda e: True); Ftr += F2; Ytr += Y2
    Fte, Yte = load(B, lambda e: e < 10); X = np.concatenate(Ftr); Y = torch.from_numpy(np.concatenate(Ytr)); print(f"{len(Ftr)} episodes, {len(X)} frames; test {len(Fte)}", flush=True)
    m = VisionProprio().cuda(); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS); S = SCALE.cuda()

    @torch.no_grad()
    def err(F, Y):
        m.eval(); e = []
        for f, y in zip(F, Y):
            p = torch.cat([m(torch.from_numpy(np.ascontiguousarray(f[c:c + 256])).cuda()) for c in range(0, len(f), 256)]).cpu().numpy() / SCALE.numpy(); e.append(np.linalg.norm(p[:, :3] - y[:len(p), :3], axis=1) * 1000)
        m.train(); e = np.concatenate(e); return float(np.median(e)), float(np.percentile(e, 90))

    for step in range(STEPS):
        ix = rng.integers(len(X), size=128); x = torch.from_numpy(X[ix]).cuda(); y = Y[ix].cuda() * S
        loss = nn.functional.smooth_l1_loss(m(x), y); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 1000 == 999: print(f"step {step + 1} loss {loss.item():.5f} real test pos mm median, p90 {err(Fte, Yte)}", flush=True)
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()}}, out)
    if "VP_TARGET" in os.environ: sys.exit(0)                               # the generated-frame check below is the Spatial gate's
    D = f"{W}/data/libero_cosmos2v_bias"; F, Y = [], []
    for g in sorted(glob.glob(f"{W}/log/wm_bias_gate/eval_after/*_chunk.mp4")):
        n = os.path.basename(g).replace("_chunk.mp4", ""); b = n.replace("bias_libero_spatial_", ""); v = mediapy.read_video(g)[:, ::2, ::2]; y = target(json.load(open(f"{B}/rec2/{b}.json"))["steps"]); k = min(len(v), len(y)); F.append(np.ascontiguousarray(v[:k])); Y.append(y[:k])
    print("generated frames (teacher, recorded commands) pos mm median, p90", err(F, Y), flush=True)
