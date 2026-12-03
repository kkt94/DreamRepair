"""World-model server for RL in imagination. The VLA (vla/.venv: transformers 4.40) and Cosmos (its own venv:
transformers 4.51) cannot share a process, so the world model runs here and the RL process sends requests over a Unix
socket (multiprocessing.connection, pickled numpy arrays):
  ("step", frames uint8 [B,256,512,3], actions float32 [B,K,7], seed int) -> uint8 [B,K,256,512,3]
  ("info",) -> {"K": chunk length, "num_steps": ..., "experiment": ...};  ("close",) -> stops the server
Run from the cosmos-predict2.5 repo root in its venv:
  wm_server.py <socket path> <checkpoint.pt> <experiment> <config.py> [num_steps] [max_batch]"""
import sys, os, time, traceback
from multiprocessing.connection import Listener
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_batch import ImaginationWM

sock, ckpt, exp, cfg = sys.argv[1:5]
num_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 35
max_batch = int(sys.argv[6]) if len(sys.argv) > 6 else 32
wm = ImaginationWM(ckpt, exp, cfg, num_steps=num_steps)
if os.path.exists(sock): os.remove(sock)
from wm_fast import fast_encode
fast_encode(wm)                                   # encodes the conditioning frame only: pixel-identical output (tools/wm_fast.py), 20-25% faster
print(f"[wm_server] ready on {sock}: {exp}, K={wm.K}, {num_steps} steps, max batch {max_batch}", flush=True)
with Listener(sock, family="AF_UNIX") as lst:
    while True:
        conn = lst.accept(); n, busy = 0, 0.0
        try:
            while True:
                msg = conn.recv()
                if msg[0] == "info":
                    conn.send({"K": wm.K, "num_steps": num_steps, "experiment": exp, "ckpt": ckpt})
                elif msg[0] == "step":
                    _, frames, actions, seed = msg[:4]; groups = msg[4] if len(msg) > 4 else None; t = time.time()
                    out = np.concatenate([wm.step(frames[i:i + max_batch], actions[i:i + max_batch], seed=seed if groups is not None else seed + i,
                                                  groups=None if groups is None else groups[i:i + max_batch]) for i in range(0, len(frames), max_batch)])
                    conn.send(out); n += len(frames); busy += time.time() - t
                elif msg[0] == "close":
                    conn.close(); print(f"[wm_server] closed after {n} branch-chunks, {busy:.0f} s busy", flush=True); sys.exit(0)
        except EOFError:
            print(f"[wm_server] client left after {n} branch-chunks, {busy:.0f} s busy", flush=True); sys.exit(0)  # do not outlive a crashed client (it holds the VRAM)
        except Exception:
            traceback.print_exc()
            try: conn.send(("error", traceback.format_exc()))
            except Exception: pass
            sys.exit(1)  # the clients all stop on an error; waiting in accept() would keep the VRAM
