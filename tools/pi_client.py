"""PIPolicy: Physical Intelligence pi0.5 (openpi pi05_libero, one checkpoint for all four suites) behind the calls the
harness (tools/cam_guard20.py) makes on rl_vla.Policy / OFTPolicy, so the rule runs unchanged:
  pv = torch.stack([pol.pixel_values(third_224, wrist_224) for ...])      # uint8 [B, 2, 224, 224, 3]
  mu = pol.mean(lang, pv, np.stack([pol.norm_proprio(proprio8(P, R, G)) for ...]))   # float32 [B, 8, 7]
  cmd = invert_gripper_action(normalize_gripper_action(row, binarize=True)) for row in pol.unnormalize(mu[i])
The policy runs in openpi's unmodified websocket server (vla/openpi/.venv, JAX), started through vla/tools/openpi_libero.py
(same server launch, keepalive fix and warm-up as the standard openpi LIBERO evaluation). Inputs are those of the official openpi
LIBERO client: both cameras rotated 180 deg at 224, state = eef pos + axis-angle + gripper qpos (= rii_core.proprio8),
raw (the server normalizes), and the prompt. Differences from the official client, both forced by the rule:
  * the rule decides every 8 commands (the world model is conditioned on 8), so the first 8 of the 10-step chunk run
    (official replan_steps = 5);
  * the harness binarizes the gripper (as for VLA-Adapter / OFT); unnormalize() maps openpi's env-convention gripper g
    to (1 - g) / 2 so that invert(normalize(.)) gives sign(g) back.
openpi servers answer one observation at a time, so a batch of B queries is spread over n_servers servers in threads."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch

V = __import__("os").environ["VLA_HOME"]
sys.path.insert(0, __import__("os").environ["DREAMREPAIR_HOME"] + "/vla_tools"); sys.path.insert(0, f"{V}/openpi/packages/openpi-client/src"); sys.path.insert(0, f"{V}/openpi/client_py310")
import openpi_libero  # noqa: E402

K = 8


class PIPolicy:
    def __init__(self, suite, log=None, ckpt="pi05_libero", n_servers=4):
        self.suite = suite; self.T, self.A = K, 7
        ck = Path(ckpt) if Path(ckpt).is_dir() else Path(V) / "openpi_assets/openpi-assets/checkpoints" / ckpt
        name = ck.name; log = log or f"/tmp/vla_rl_pi_{os.getpid()}.log"
        self.pols = []
        for i in range(n_servers):
            port, proc = openpi_libero.start_server(name, ck.resolve(), f"{log}.{i}")
            p = openpi_libero.OpenpiPolicy("127.0.0.1", port, proc); print(f"[pi] server {i} warm-up {p.warmup():.1f}s", flush=True); self.pols.append(p)
        self.ex = ThreadPoolExecutor(n_servers)

    def pixel_values(self, full, wrist, lang=None):
        return torch.from_numpy(np.stack([np.asarray(full, np.uint8), np.asarray(wrist, np.uint8)]))

    def norm_proprio(self, state):
        return np.asarray(state, np.float64)  # openpi normalizes inside the server

    def _one(self, i, img, wrist, st, lang):
        a = self.pols[i % len(self.pols)].infer({"observation/image": np.ascontiguousarray(img, np.uint8), "observation/wrist_image": np.ascontiguousarray(wrist, np.uint8),
                                                 "observation/state": np.asarray(st), "prompt": str(lang)})["actions"]
        a = np.asarray(a, np.float32); assert len(a) >= K, f"chunk of {len(a)} < {K}"
        return a[:K]

    def mean(self, lang, pv, proprio):
        pv = pv.numpy() if isinstance(pv, torch.Tensor) else np.asarray(pv)
        n = len(self.pols); out = [None] * len(pv)

        def run(s):  # server s answers queries s, s + n, ... one after another (a websocket is not shared between threads)
            for i in range(s, len(pv), n): out[i] = self._one(s, pv[i, 0], pv[i, 1], proprio[i], lang)
        list(self.ex.map(run, range(n)))
        return torch.from_numpy(np.stack(out))

    def unnormalize(self, a):
        x = np.array(a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else a, np.float64)
        x[..., -1] = (1.0 - x[..., -1]) / 2.0
        return x
