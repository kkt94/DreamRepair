"""Success judge for imagined rollouts: P(task solved | two-view frame, instruction). LIBERO ends an episode at the
first step its success predicate holds, so the last frames of successful episodes are positives; frames of failed
episodes and frames more than 15 steps before the end of successful ones are negatives. Trained on real frames
(demos + Pro rollouts, train splits of data/libero_cosmos2v), validated on the held-out real episodes (val,
val_rollout): per-frame AUROC and episode-level accuracy (max over the last 12 frames > 0.5 vs the recorded outcome).
Small CNN on 128x256 (both views at half resolution) with the instruction as a learned embedding (FiLM). CPU only.
Usage: success_judge.py [epochs]  -> data/success_judge.pt (+ instruction list)"""
import sys, glob, json, os, random, numpy as np, torch, torch.nn as nn
W = __import__("os").environ["DREAMREPAIR_HOME"]; ROOT = f"{W}/data/libero_cosmos2v"


def load(af, idx):
    import mediapy
    j = json.load(open(af)); vs = [mediapy.read_video(f"{ROOT}/{v['video_path']}") for v in j["videos"][:2]]
    n = min(len(v) for v in vs); idx = [i for i in idx(n) if 0 <= i < n]
    fr = np.concatenate([v[idx][:, ::2, ::2] for v in vs], axis=2)          # (k, 128, 256, 3)
    return j, n, idx, fr


def norm_lang(s):
    s = s.split(" view ")[0]                                                  # rollout instructions carry " view ... initstate N"
    return s[:s.rindex(" light ")] if " light " in s else s                   # LIBERO-Plus Light Conditions: "<base task> light N"


def is_success(j):
    return bool(j.get("success", True))                                       # demos (no field) are all successful


def sample_split(split, neg_per_ep=6):
    X, T, Y = [], [], []
    for af in sorted(glob.glob(f"{ROOT}/annotation/{split}/*.json")):
        j = json.load(open(af)); ok = is_success(j)
        pick = (lambda n: [n - 1, n - 2] + random.sample(range(0, max(1, n - 15)), min(neg_per_ep, max(1, n - 15)))) if ok \
            else (lambda n: random.sample(range(n), min(neg_per_ep + 2, n)))
        j, n, idx, fr = load(af, pick)
        X.append(fr); T += [norm_lang(j["language"])] * len(idx)
        Y += [float(ok and i >= n - 2) for i in idx]
    return np.concatenate(X), T, np.array(Y, np.float32)


class Judge(nn.Module):
    def __init__(s, n_task, d=64):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())
        s.enc = nn.ModuleList([c(3, d), c(d, d), c(d, 2 * d), c(2 * d, 4 * d), c(4 * d, 4 * d)])   # 128x256 -> 4x8
        s.emb = nn.Embedding(n_task, 2 * 4 * d * 5)
        s.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * d * 4 * 8, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(s, x, t):
        x = x.permute(0, 3, 1, 2).float() / 127.5 - 1; film = s.emb(t).chunk(10, dim=1)
        for k, blk in enumerate(s.enc):
            x = blk(x); g, b = film[2 * k][:, :x.shape[1]], film[2 * k + 1][:, :x.shape[1]]
            x = x * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return s.head(x)[:, 0]


def auroc(p, y):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); P = y.sum(); N = len(y) - P
    return (r[y == 1].sum() - P * (P + 1) / 2) / max(P * N, 1)


def predict(model, fr, tid, bs=256):
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(fr[i:i + bs]), torch.full((len(fr[i:i + bs]),), tid))).numpy()
                               for i in range(0, len(fr), bs)])


if __name__ == "__main__":
    EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    torch.set_num_threads(int(os.environ.get("JUDGE_THREADS", 32))); torch.manual_seed(0); random.seed(0); np.random.seed(0)
    Xtr, Ttr, Ytr = sample_split("train")
    tasks = sorted(set(Ttr)); tix = {t: i for i, t in enumerate(tasks)}
    Ttr = np.array([tix[t] for t in Ttr])
    print(f"train frames {len(Xtr)} (pos {int(Ytr.sum())}), {len(tasks)} instructions", flush=True)
    model = Judge(len(tasks)); opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=1e-4)
    pw = torch.tensor((1 - Ytr.mean()) / Ytr.mean())
    for ep in range(EPOCHS):
        perm = np.random.permutation(len(Xtr)); tot = 0
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; x = torch.from_numpy(Xtr[b])
            if random.random() < 0.5:                                          # mild photometric jitter: generated frames
                x = (x.float() * (0.85 + 0.3 * torch.rand(len(b), 1, 1, 1)) + 10 * torch.randn(len(b), 1, 1, 3)).clamp(0, 255)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x, torch.from_numpy(Ttr[b])), torch.from_numpy(Ytr[b]), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        print(f"epoch {ep + 1}: loss {tot / len(perm):.4f}", flush=True)
    model.eval(); torch.save({"model": model.state_dict(), "tasks": tasks}, f"{W}/data/success_judge.pt")
    for split in ("val", "val_rollout"):
        ps, ys, ep_ok = [], [], []
        for af in sorted(glob.glob(f"{ROOT}/annotation/{split}/*.json")):
            j, n, idx, fr = load(af, lambda n: list(range(n)))
            if norm_lang(j["language"]) not in tix: continue
            p = predict(model, fr, tix[norm_lang(j["language"])]); ok = is_success(j)
            y = np.zeros(n); y[-2:] = float(ok); keep = np.r_[np.arange(0, max(0, n - 15)), np.arange(n - 2, n)] if ok else np.arange(n)
            ps.append(p[keep]); ys.append(y[keep]); ep_ok.append((p[-12:].max() > 0.5) == ok)
        ps, ys = np.concatenate(ps), np.concatenate(ys)
        print(f"{split}: {len(ep_ok)} episodes, frame AUROC {auroc(ps, ys):.3f}, episode outcome accuracy {np.mean(ep_ok):.3f}, "
              f"false-positive frames {np.mean(ps[ys == 0] > 0.5):.4f}", flush=True)
