"""OFTPolicy: OpenVLA-OFT behind the same calls the harness (tools/cam_guard.py, tools/stale_eval.py) makes on
rl_vla.Policy, so a run can switch VLA without touching the rule:
  pv = torch.stack([pol.pixel_values(third_224, wrist_224) for ...])      # uint8 [B, 2, H, W, 3] (raw images; OFT's
                                                                          #   center crop + processor run in the server)
  mu = pol.mean(lang, pv, np.stack([pol.norm_proprio(proprio8(P, R, G)) for ...]))   # float32 cpu tensor [B, 8, 7]
  cmd = invert_gripper_action(normalize_gripper_action(row, binarize=True)) for row in pol.unnormalize(mu[i])
The policy runs in tools/oft_server.py (vla/env_oft), started here as a subprocess on the visible GPU; it stops when
this process exits (closed socket). Checkpoint by suite: moojink/openvla-7b-oft-finetuned-<suite>."""
import atexit, os, subprocess, sys, time
from multiprocessing.connection import Client
import numpy as np, torch

W = __import__("os").environ["DREAMREPAIR_HOME"]; V = __import__("os").environ["VLA_HOME"]


class OFTPolicy:
    def __init__(self, suite, log=None, ckpt=None, max_batch=16, bench="libero"):
        self.suite = suite; self.sock = f"/tmp/vla_rl_oft_{os.getpid()}_{id(self)}.sock"
        env = dict(os.environ, HF_HOME=f"{V}/hf_cache", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   PYTHONPATH=f"{V}/{'LIBERO' if bench == 'libero' else 'LIBERO-plus'}:{V}/openvla-oft", VIRTUAL_ENV=f"{V}/env_oft")
        env["PATH"] = f"{V}/env_oft/bin:" + env.get("PATH", "")
        if ckpt: env["OFT_CKPT"] = ckpt
        self.log = log or f"{self.sock[:-5]}.log"
        self.srv = subprocess.Popen([f"{V}/env_oft/bin/python", f"{W}/tools/oft_server.py", self.sock, suite, str(max_batch)], cwd=f"{V}/openvla-oft",
                                    env=env, stdout=open(self.log, "x"), stderr=subprocess.STDOUT)
        atexit.register(self.close)
        while not os.path.exists(self.sock):
            assert self.srv.poll() is None, f"oft_server died, see {self.log}"; time.sleep(2)
        self.conn = Client(self.sock, family="AF_UNIX"); self.info = self._call(("info",)); self.unnorm_key = self.info["unnorm_key"]
        self.T, self.A = self.info["K"], self.info["A"]

    def _call(self, msg):
        self.conn.send(msg); o = self.conn.recv()
        if isinstance(o, tuple) and o and o[0] == "error": raise RuntimeError("oft_server: " + o[1])
        return o

    def pixel_values(self, full, wrist, lang=None):
        """uint8 [2, H, W, 3] = third-person then wrist (harness frames, already rotated 180 as get_libero_image)"""
        return torch.from_numpy(np.stack([np.asarray(full, np.uint8), np.asarray(wrist, np.uint8)]))

    def norm_proprio(self, state):
        """openvla-oft normalize_proprio with the checkpoint's proprio q01/q99 (float64, as get_vla_action passes it)"""
        return self._call(("norm_proprio", np.asarray(state, np.float64)))

    def mean(self, lang, pv, proprio):
        """normalized action chunk [B, 8, 7] float32 (cpu tensor) for B queries sharing one instruction"""
        pv = pv.numpy() if isinstance(pv, torch.Tensor) else np.asarray(pv)
        return torch.from_numpy(self._call(("act", pv[:, 0], pv[:, 1], np.asarray(proprio, np.float64), lang)))

    def unnormalize(self, a_norm):
        """[8, 7] (or [B, 8, 7]) -> float64 actions as run_libero_eval takes them from get_action (before process_action)"""
        x = a_norm.detach().cpu().numpy() if isinstance(a_norm, torch.Tensor) else np.asarray(a_norm)
        return self._call(("unnorm", x))

    def ref(self, full, wrist, raw_state, lang):
        """the official get_vla_action on one observation (unnormalized [8, 7]), for checking"""
        return self._call(("ref", np.asarray(full, np.uint8), np.asarray(wrist, np.uint8), np.asarray(raw_state, np.float64), lang))

    def close(self):
        if getattr(self, "srv", None) is None: return
        try: self.conn.send(("close",))
        except Exception: pass
        try: self.srv.wait(timeout=60)
        except subprocess.TimeoutExpired: self.srv.kill()   # our own child only
        self.srv = None
        if os.path.exists(self.sock): os.remove(self.sock)
