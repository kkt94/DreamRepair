"""Proprioception model for imagined rollouts: the VLA (VLA-Adapter-Pro) reads the 8-d LIBERO proprio (eef position,
eef axis-angle, 2 gripper finger positions), which a video world model does not produce. This MLP predicts the next
proprio from the current one, the previous motion and the last two commands:
  in  = [pos_t - pos_{t-1}, rotvec(R_{t-1}^T R_t), 6-d R_t, grip_t (2), cmd_t (7), cmd_{t-1} (7)]
  out = [pos_{t+1} - pos_t, rotvec(R_t^T R_{t+1}), grip_{t+1}]
Trained on the recorded Pro rollouts (exact per-step states, rec2 json) of the rollout train split; evaluated open-loop
(fed its own predictions) on the val_rollout episodes, against holding the last pose. CPU only.
Usage: proprio_dyn.py [epochs]  -> data/proprio_dyn.pt"""
import sys, glob, json, os, numpy as np, torch, torch.nn as nn
from scipy.spatial.transform import Rotation as Rot
W = __import__("os").environ["DREAMREPAIR_HOME"]


def episodes():
    for S in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        n = 0
        for jf in sorted(glob.glob(f"{W}/data/rollouts_rec2/{S}/rec2/*.json")):
            if not os.path.exists(jf[:-5] + "_full.mp4"): continue
            sp = "val" if n % 10 == 0 else "train"; n += 1                  # rec2_to_cosmos.py split
            st = json.load(open(jf))["steps"]
            pos = np.array([s["pos"] for s in st]); R = Rot.from_quat(np.array([s["quat"] for s in st]))
            grip = np.array([s["grip"] for s in st], dtype=float)
            cmd = np.array([[0] * 6 + [-1]] + [s["action"] for s in st[1:]], dtype=float)  # cmd[t]: step t-1 -> t
            yield sp, pos, R, grip, cmd


def feats(pos, R, grip, cmd, t):
    """features at time t (t >= 1); cmd[t+1] moves t -> t+1"""
    dp = pos[t] - pos[t - 1]; dr = (R[t - 1].inv() * R[t]).as_rotvec(); m = R[t].as_matrix()[:, :2].T.ravel()
    return np.concatenate([dp * 100, dr * 10, m, grip[t] * 25, cmd[t + 1], cmd[t]])


def target(pos, R, grip, t):
    return np.concatenate([(pos[t + 1] - pos[t]) * 100, (R[t].inv() * R[t + 1]).as_rotvec() * 10, grip[t + 1] * 25])


class Dyn(nn.Module):
    def __init__(s, d_in=28, d_out=8, h=512):                    # feats(): 3+3+6+2+7+7
        super().__init__(); s.f = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d_out))

    def forward(s, x): return s.f(x)


def rollout(model, pos, R, grip, cmd, t0, H):
    """open-loop from the true state at t0-1, t0; returns predicted pos / R / grip for t0+1 .. t0+H"""
    P, Q, G = [pos[t0 - 1], pos[t0]], [R[t0 - 1], R[t0]], [grip[t0 - 1], grip[t0]]
    for k in range(H):
        t = t0 + k
        x = np.concatenate([(P[-1] - P[-2]) * 100, (Q[-2].inv() * Q[-1]).as_rotvec() * 10, Q[-1].as_matrix()[:, :2].T.ravel(),
                            G[-1] * 25, cmd[t + 1], cmd[t]])
        y = model(torch.tensor(x, dtype=torch.float32)[None])[0].double().numpy() if model else np.r_[np.zeros(6), G[-1] * 25]
        P.append(P[-1] + y[:3] / 100); Q.append(Q[-1] * Rot.from_rotvec(y[3:6] / 10)); G.append(y[6:8] / 25)
    return np.array(P[2:]), Q[2:], np.array(G[2:])


if __name__ == "__main__":
    EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    torch.set_num_threads(16); torch.manual_seed(0)
    data = list(episodes()); tr = [e for e in data if e[0] == "train"]; va = [e for e in data if e[0] == "val"]
    X, Y = [], []
    for _, pos, R, grip, cmd in tr:
        for t in range(1, len(pos) - 1):
            X.append(feats(pos, R, grip, cmd, t)); Y.append(target(pos, R, grip, t))
    X = torch.tensor(np.array(X), dtype=torch.float32); Y = torch.tensor(np.array(Y), dtype=torch.float32)
    print(f"{len(tr)} train / {len(va)} val episodes, {len(X)} transitions", flush=True)
    model = Dyn(X.shape[1], Y.shape[1]); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    for ep in range(EPOCHS):
        perm = torch.randperm(len(X)); tot = 0
        for i in range(0, len(X), 1024):
            b = perm[i:i + 1024]; loss = nn.functional.mse_loss(model(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sched.step()
        if ep % 5 == 4 or ep == EPOCHS - 1: print(f"epoch {ep + 1}: train mse {tot / len(X):.5f}", flush=True)
    model.eval(); torch.save(model.state_dict(), f"{W}/data/proprio_dyn.pt")
    with torch.no_grad():
        for H in (12, 48, 96):
            err = {"mlp": [], "hold": []}
            for _, pos, R, grip, cmd in va:
                for t0 in range(10, len(pos) - H - 1, 24):
                    for name, m in (("mlp", model), ("hold", None)):
                        P, Q, G = rollout(m, pos, R, grip, cmd, t0, H)
                        err[name].append((np.linalg.norm(P[-1] - pos[t0 + H]) * 1000,
                                          np.degrees((Q[-1].inv() * R[t0 + H]).magnitude()), np.abs(G[-1] - grip[t0 + H]).max() * 1000))
            for name in err:
                e = np.array(err[name]); print(f"H={H:3d} {name:5s} n={len(e)}: pos {np.median(e[:, 0]):6.1f} mm (p90 {np.percentile(e[:, 0], 90):6.1f}), "
                                               f"rot {np.median(e[:, 1]):5.2f} deg, grip {np.median(e[:, 2]):5.2f} mm", flush=True)
