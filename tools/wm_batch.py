"""Batched imagination with the two-view LIBERO world model, for RL in imagination.

ImaginationWM(ckpt, experiment, config_file, num_steps).step(frames, actions, seed) -> next frames
  frames  uint8 [B, 256, 512, 3]  current observation of each branch (third-person | wrist)
  actions float [B, K, 7]         the K commands each branch executes (K = 4 (state_t - 1), 8 for the two-view model)
  returns uint8 [B, K, 256, 512, 3], frame k = observation after k + 1 commands
Row i of two calls with the same seed and batch size gets the same initial and per-step noise, so twin branches that
differ only in their commands are compared under common random numbers (place twins at the same row of two calls).

Guidance 0 (what the LIBERO model is evaluated with) is cond_v + 0 * (cond_v - uncond_v) = cond_v, so the uncond
branch is skipped, halving the cost of the 35-step teacher. Distilled (DMD2) checkpoints use their own few-step sampler. Run from the
cosmos-predict2.5 repo root in its venv."""
import types
import numpy as np, torch
from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
from cosmos_predict2._src.predict2.inference.get_t5_emb import get_text_embedding


def _cond_velocity_fn(self, data_batch, guidance=0.0, is_negative_prompt=False):
    """get_velocity_fn_from_batch of the action-conditioned rectified-flow model (velocity = cond_v + guidance (cond_v -
    uncond_v)), computing only the branch that guidance 0 uses: cond_v."""
    assert guidance == 0, "cond-only velocity is exact only for guidance 0"
    from cosmos_predict2._src.predict2.conditioner import DataType
    n_cond = data_batch.get("num_conditional_frames", 1)
    condition, _ = self.conditioner.get_condition_uncondition(data_batch)
    condition = condition.edit_data_type(DataType.IMAGE if self.is_image_batch(data_batch) else DataType.VIDEO)
    _, x0, _ = self.get_data_and_condition(data_batch)
    condition = condition.set_video_condition(
        gt_frames=x0, random_min_num_conditional_frames=self.config.min_num_conditional_frames,
        random_max_num_conditional_frames=self.config.max_num_conditional_frames, num_conditional_frames=n_cond,
        conditional_frames_probs=self.config.conditional_frames_probs)
    condition = condition.edit_for_inference(is_cfg_conditional=True, num_conditional_frames=n_cond)
    _, condition, _, _ = self.broadcast_split_for_model_parallelsim(x0, condition, None, None)
    return lambda noise, noise_x, timestep: self.denoise(noise, noise_x, timestep, condition)


class ImaginationWM:
    def __init__(self, ckpt, experiment, config_file, num_steps=35):
        torch.enable_grad(False)
        self.cli = Video2WorldInference(experiment_name=experiment, ckpt_path=ckpt, s3_credential_path="",
                                        context_parallel_size=1, config_file=config_file)
        self.model, self.num_steps = self.cli.model, num_steps
        self.K = 4 * (self.model.config.state_t - 1)
        self.distilled = "dmd2" in experiment
        if not self.distilled:
            self.model.get_velocity_fn_from_batch = types.MethodType(_cond_velocity_fn, self.model)
        te = self.model.text_encoder                                            # the empty prompt, as Video2WorldInference embeds it
        self.t5 = get_text_embedding("") if te is None else \
            te.compute_text_embeddings_online(data_batch={"ai_caption": [""], "images": None}, input_caption_key="ai_caption")

    @torch.no_grad()
    def step(self, frames, actions, seed=0, groups=None):
        """groups: int per row; rows of one group share their generation noise (distilled model), seeded by (seed, group)"""
        frames = np.asarray(frames); actions = torch.as_tensor(np.asarray(actions, np.float32))
        B, H, W, _ = frames.shape; K = self.K
        assert actions.shape[:2] == (B, K), actions.shape
        vid = torch.zeros(B, 3, K + 1, H, W, dtype=torch.uint8)
        vid[:, :, 0] = torch.from_numpy(frames).permute(0, 3, 1, 2)
        batch = {"dataset_name": "video_data", "video": vid.cuda(), "action": actions.cuda().to(torch.bfloat16),
                 "fps": torch.full((B,), 4.0).cuda().to(torch.bfloat16),
                 "padding_mask": torch.zeros(B, 1, H, W).cuda().to(torch.bfloat16), "num_conditional_frames": 1,
                 "t5_text_embeddings": self.t5.repeat(B, 1, 1).cuda().to(torch.bfloat16),
                 "neg_t5_text_embeddings": self.t5.repeat(B, 1, 1).cuda().to(torch.bfloat16)}
        if self.distilled:
            kw = {}
            if groups is not None:
                tk = self.model.tokenizer; dev = self.model.tensor_kwargs["device"]
                shape = [self.model.config.state_ch, tk.get_latent_num_frames(K + 1), H // tk.spatial_compression_factor, W // tk.spatial_compression_factor]
                kw["init_noise"] = torch.stack([torch.randn(*shape, dtype=torch.float32, device=dev, generator=torch.Generator(device=dev).manual_seed(int(seed * 1009 + g))) for g in groups])
            lat = self.model.generate_samples_from_batch(batch, seed=seed, n_sample=B, num_steps=self.num_steps, **kw)
        else:
            lat = self.model.generate_samples_from_batch(batch, guidance=0, seed=seed, n_sample=B, num_steps=self.num_steps,
                                                         is_negative_prompt=False)
        v = self.model.decode(lat)                                              # [B, 3, K + 1, H, W] in [-1, 1]
        v = ((v.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        return v[:, :, 1:].permute(0, 2, 3, 4, 1).cpu().numpy()


if __name__ == "__main__":   # smoke test: equality with Video2WorldInference (B=1) and batch throughput
    import sys, time, json, glob, mediapy
    ckpt, exp, cfg, root = sys.argv[1:5]
    wm = ImaginationWM(ckpt, exp, cfg, num_steps=int(sys.argv[5]) if len(sys.argv) > 5 else 35)
    af = sorted(glob.glob(f"{root}/annotation/val/*.json"))[0]; j = json.load(open(af))
    gt = np.concatenate([mediapy.read_video(f"{root}/{v['video_path']}") for v in j["videos"][:2]], axis=2)
    a = np.asarray(j["action"], np.float32)[:wm.K]
    ref_in = torch.from_numpy(gt[0]).permute(2, 0, 1)[None, :, None].repeat(1, 1, wm.K + 1, 1, 1); ref_in[:, :, 1:] = 0
    if not wm.distilled:
        wm.model.get_velocity_fn_from_batch = types.MethodType(type(wm.model).get_velocity_fn_from_batch, wm.model)
        ref = wm.cli.generate_vid2world(prompt="", input_path=ref_in, action=torch.from_numpy(a), guidance=0, num_video_frames=wm.K + 1,
                                        num_latent_conditional_frames=1, resolution="none", seed=0, num_steps=wm.num_steps)
        ref = ((ref[0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[:, 1:].permute(1, 2, 3, 0).cpu().numpy()
        wm.model.get_velocity_fn_from_batch = types.MethodType(_cond_velocity_fn, wm.model)
        out = wm.step(gt[:1], a[None], seed=0)[0]
        print("max |cond-only - reference| =", np.abs(out.astype(int) - ref.astype(int)).max(), flush=True)
    for B in (1, 8, 16, 32):
        x = np.repeat(gt[:1], B, 0); aa = np.repeat(a[None], B, 0)
        wm.step(x, aa, seed=1); torch.cuda.synchronize(); t = time.time()
        o = wm.step(x, aa, seed=1); torch.cuda.synchronize(); dt = time.time() - t
        o2 = wm.step(x, aa, seed=1)
        print(f"B={B:3d}: {dt:.2f} s per call, {dt / B * 1000:.0f} ms per branch-chunk; same seed reproducible: {np.array_equal(o, o2)}; "
              f"rows differ: {B == 1 or not np.array_equal(o[0], o[1])}; peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
