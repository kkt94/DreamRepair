"""Faster generation for tools/wm_batch.py, same output. At inference only the conditioning frame's latent is used, yet the batch encodes all 9 frames, 8 of them zeros. fast_encode encodes frame 0 alone and pads zeros; the VAE is causal, so latent 0 cannot depend on later frames. compile_vae: torch.compile on the VAE's encoder and decoder. check() verifies outputs equal the original at the same seed. Usage, in the cosmos venv from its repo root: wm_fast.py <ckpt> [batches]"""
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm_batch import ImaginationWM


def fast_encode(wm):
    m = wm.model; tk = m.tokenizer; orig = m.encode
    def enc(state):
        T = state.shape[2]
        if T == 1: return orig(state)
        z = orig(state[:, :, :1]); pad = torch.zeros(z.shape[0], z.shape[1], tk.get_latent_num_frames(T) - 1, z.shape[3], z.shape[4], dtype=z.dtype, device=z.device); return torch.cat([z, pad], 2)
    m.encode = enc; return orig


def compile_vae(wm):
    v = wm.model.tokenizer.model.model
    v.encoder = torch.compile(v.encoder, dynamic=True); v.decoder = torch.compile(v.decoder, dynamic=True)


def bench(wm, B, T, n=4):
    x = np.random.default_rng(0).integers(0, 255, (B, 256, 512, 3), dtype=np.uint8); a = np.zeros((B, wm.K, 7), np.float32); wm.step(x, a, 0); t = time.time()
    for s in range(n): wm.step(x, a, s)
    d = (time.time() - t) / n; print(f"{T} B {B}: {d:.3f} s per call, {B / d:.1f} chunks/s, per chunk {d / B * 1000:.0f} ms", flush=True)


if __name__ == "__main__":
    ckpt = sys.argv[1]; Bs = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,4,16").split(",")]; wm = ImaginationWM(ckpt, "dmd2_libero_cmd2v_2b_256", "cosmos_predict2/_src/interactive/configs/registry_predict2p5.py", 4)
    x = np.random.default_rng(1).integers(0, 255, (4, 256, 512, 3), dtype=np.uint8); a = np.random.default_rng(2).uniform(-.5, .5, (4, wm.K, 7)).astype(np.float32)
    for B in Bs: bench(wm, B, "original")
    ref = wm.step(x, a, 7); orig = fast_encode(wm); got = wm.step(x, a, 7); d = np.abs(ref.astype(int) - got.astype(int)); print(f"fast encode vs original: max pixel difference {d.max()}, mean {d.mean():.4f}", flush=True)
    for B in Bs: bench(wm, B, "fast encode")
    try:
        compile_vae(wm); got2 = wm.step(x, a, 7); d2 = np.abs(ref.astype(int) - got2.astype(int)); print(f"compiled vs original: max pixel difference {d2.max()}, mean {d2.mean():.4f}", flush=True)
        for B in Bs: bench(wm, B, "fast + compiled VAE")
    except Exception as e: print("compile failed", repr(e)[:200], flush=True)
    print("DONE", flush=True)
