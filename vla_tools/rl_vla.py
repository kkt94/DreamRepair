"""
On-policy RL fine-tuning of VLA-Adapter(-Pro / C3) on LIBERO with the runtime correction IN THE LOOP.

Formulation (see RL_PLAN.md): group-relative policy optimisation with a Gaussian exploration policy around the
deterministic L1 action head,
    a_chunk ~ N(mu_theta(o), diag(sigma^2))      in the normalized (bounds_q99) action space, 8 x 7 per query,
the runtime stack (intent-tracking feedback v2 + joint OOD gate, state correction, optionally view consensus) is part
of the ENVIRONMENT: it sees the policy's sampled action and may change what reaches the simulator, but the policy is
trained only on its own sampled actions (never on the corrected ones). Rewards are binary task success (plus optional
small, a-priori-fixed shaping terms), advantages are group-relative (K rollouts that share task, scene seed and robot
/ camera / lighting perturbation and differ only in exploration noise), and the update is a PPO-clipped surrogate per
action element (token-level, as in GRPO) with ratios computed from the stored rollout mean mu_old.

--algo sao (default grpo): Single-rollout Asynchronous Optimization (Hou et al., arXiv 2607.07508) on the same policy,
environment, perturbation sampler and lr. One rollout per sampled plan (no groups); a rollout thread keeps all env
workers busy with the LATEST weights while the learner (main thread) updates from a FIFO buffer of finished
trajectories (see train_sao); every decision stores its behaviour mean and policy version, so the importance ratio
is always against the policy that generated the action and staleness = learner version - behaviour version.
Double-sided mask instead of a clip: f(r) = r if 1 - eps_low < r < 1 + eps_high else 0 (per action element),
loss = -mean[ sg(f(r)) * A * log pi_theta(a|s) ]. Critic = small MLP on the stop-gradient action-query feature of the
same forward (ValueHead); K value steps per policy step on Monte-Carlo returns (lambda_critic = 1); policy advantages
from GAE over chunk decisions with gamma and the length-adaptive lambda = 1 - 1 / (alpha * l).

No evaluation data: scenes come from env.reset() sampling on the suite's TRAINING tasks (env.seed per episode; the
LIBERO init-state files and LIBERO-Plus are never loaded); robot perturbations (drift / true / none, as in
gen_corrected_rollouts.py) and the generic camera-pose / lighting jitter are drawn here; the evaluation hook uses a
disjoint seed stream of the same training-task sampling.

Process layout: the main process holds the policy (inference for all rollouts, batched per prompt) and the learner;
N env worker processes each run one LIBERO env + correction wrappers and execute whole action chunks per message.

Run inside `source vla/activate.sh libero` (cwd VLA-Adapter):
    python ../tools/rl_vla.py train --suite libero_spatial \
        --ckpt "../runs/libero_spatial/configs+libero_spatial_no_noops+b16+lr-2e-05+lora-r64+dropout-0.0--image_aug--C3_matchdrop--2000_chkpt" \
        --feedback_cal ../evals/calibration/intent_mlp_spatial_ood.json --state_cal ../evals/calibration/state_libero_spatial.json \
        --consensus ../evals/calibration/C3_train.json --out ../runs/rl/libero_spatial/<name>
    python ../tools/rl_vla.py export --base <ckpt> --iter_dir <out>/iter_0010 --out <merged_dir>   # parallel_eval format
"""

import argparse
import collections
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

KINDS = ("drift", "true", "none")


# ----------------------------------------------------------------------------------------------------------------------
# Episode plans: everything that defines a group (task, scene seed, robot / camera / lighting perturbation)
# ----------------------------------------------------------------------------------------------------------------------
def parse_mix(spec):
    mix = {}
    for item in spec.split(","):
        k, v = item.split(":")
        assert k in KINDS, f"unknown perturbation type {k}"
        mix[k] = float(v)
    s = sum(mix.values())
    return {k: v / s for k, v in mix.items()}


def plan_cell(plan):
    """Difficulty cell of a plan: perturbation kind, sigma bin (0.1 rad), camera / lighting jitter on or off."""
    return f"{plan['kind']}|{int(plan['sigma'] / 0.1)}|{int(bool(plan['cam']))}|{int(bool(plan['light']))}"


class Curriculum:
    """Difficulty-targeted sampling of TRAINING plans: candidate plans are drawn in index order from the training
    stream and accepted with probability max(min_accept, 4 p (1 - p)), p = running success rate of the plan's cell
    (prior 0.5), so groups with mixed outcomes (the only ones with a group-relative signal) are preferred. Uses only
    the outcomes of our own training rollouts."""

    def __init__(self, args, n_tasks, state=None):
        self.args, self.n_tasks = args, n_tasks
        self.next_index = (state or {}).get("next_index", 0)
        self.stats = (state or {}).get("stats", {})   # cell -> [successes, trials] (exponentially decayed)

    def p(self, cell):
        s, n = self.stats.get(cell, [1.0, 2.0])
        return s / n

    def draw(self, n_groups, it):
        rng = np.random.default_rng([self.args.seed, 3, it])
        plans = []
        while len(plans) < n_groups:
            plan = make_plan(self.args, 0, self.next_index, self.n_tasks)
            self.next_index += 1
            p = self.p(plan_cell(plan))
            if not self.args.adaptive or rng.uniform() < max(self.args.adaptive_min_accept, 4 * p * (1 - p)):
                plans.append(plan)
        return plans

    def update(self, results, decay=0.9):
        for cell in self.stats:
            self.stats[cell] = [v * decay for v in self.stats[cell]]
        for r in results:
            s = self.stats.setdefault(plan_cell(r["plan"]), [1.0, 2.0])
            s[0] += float(r["success"]); s[1] += 1.0

    def state(self):
        return {"next_index": self.next_index, "stats": self.stats}


def make_plan(args, stream, index, n_tasks):
    """Deterministic in (--seed, stream, index). stream 0 = training rollouts, stream 1 = held-out evaluation seeds
    (both are env.reset() samples of the TRAINING tasks; the streams never share an env seed)."""
    rng = np.random.default_rng([args.seed, stream, index])
    mix = parse_mix(args.mix)
    kinds = sorted(mix)
    kind = kinds[rng.choice(len(kinds), p=[mix[k] for k in kinds])]
    sigma = float(rng.uniform(args.sigma_min, args.sigma_max)) if kind != "none" else 0.0
    cam = None
    if rng.uniform() < args.cam_jitter_prob:   # generic small agent-view camera pose jitter (MuJoCo model level)
        cam = {"dpos": (rng.normal(0, 1, 3) * args.cam_pos_std).tolist(),
               "rotvec": (rng.normal(0, 1, 3) * np.deg2rad(args.cam_rot_std_deg)).tolist()}
    light = None
    if rng.uniform() < args.light_prob:        # generic lighting jitter: diffuse scale + light position offset
        light = {"diffuse_scale": float(rng.uniform(*args.light_scale)), "dpos": rng.normal(0, args.light_pos_std, 3).tolist()}
    return {
        "stream": stream, "index": int(index), "task_id": int(index % n_tasks), "kind": kind, "sigma": sigma,
        "z": rng.standard_normal(7).tolist(), "nominal_noise": rng.normal(0.0, 0.02, 7).tolist(),
        # stream offset keeps training and held-out env seeds disjoint
        "env_seed": int((args.seed * 1_000_003 + stream * 500_000_029 + index) % (2 ** 31 - 1)),
        "cam": cam, "light": light,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Env worker process
# ----------------------------------------------------------------------------------------------------------------------
def env_worker(conn, wid, cfg):
    """Holds at most one LIBERO env (+ correction wrappers). Commands: ("start", plan) -> packet after the idle steps;
    ("chunk", actions[H, 7]) -> executes up to H env actions (already unnormalized / gripper-processed), returns the
    packet at the next query or the terminal packet; ("close", None)."""
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg["threads"]))
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    from libero.libero import benchmark
    import experiments.robot.libero.run_libero_eval as E
    from gen_corrected_rollouts import start_episode, wrap_env

    suite = benchmark.get_benchmark_dict()[cfg["suite"]]()
    fbc = json.loads(Path(cfg["feedback_cal"]).read_text())["feedback"] if cfg["feedback_cal"] else None
    state_cal = json.loads(Path(cfg["state_cal"]).read_text())["state"] if cfg["state_cal"] else None
    max_steps = E.TASK_MAX_STEPS[cfg["suite"]]
    cur = {"task_id": None, "env": None, "hooks": None, "nominal": None, "lo": None, "hi": None, "lang": None}
    ep = {}

    def build(task_id):
        if cur["env"] is not None:
            cur["env"].close()
        task = suite.get_task(task_id)
        env, lang = E.get_libero_env(task, "openvla", resolution=256)
        if fbc is not None:
            env, hooks = wrap_env(env, fbc, state_cal)
        else:   # correction off (ablation): keep the recorder / true-pose hook semantics of wrap_env without v2
            env, hooks = wrap_env_nocorr(env, state_cal)
        robot = env.env.robots[0]
        nominal = np.array(robot.init_qpos, dtype=np.float64)
        jr = np.array(env.env.sim.model.jnt_range[robot._ref_joint_indexes])
        # randomisation hook: applied right after every (hard) reset, i.e. on the fresh MjModel of this episode
        raw_reset = env.reset

        def randomized_reset(*a, _reset=raw_reset, **k):
            out = _reset(*a, **k)
            apply_randomization(env.env.sim, ep.get("plan", {}))
            return out
        env.reset = randomized_reset
        cur.update(task_id=task_id, env=env, hooks=hooks, nominal=nominal, lo=jr[:, 0] + 0.05, hi=jr[:, 1] - 0.05, lang=lang)

    def apply_randomization(sim, plan):
        if plan.get("cam"):
            cid = sim.model.camera_name2id("agentview")
            sim.model.cam_pos[cid] = sim.model.cam_pos[cid] + np.asarray(plan["cam"]["dpos"])
            q = sim.model.cam_quat[cid]  # wxyz
            R = Rot.from_rotvec(plan["cam"]["rotvec"]) * Rot.from_quat([q[1], q[2], q[3], q[0]])
            x, y, z, w = R.as_quat()
            sim.model.cam_quat[cid] = [w, x, y, z]
        if plan.get("light"):
            sim.model.light_diffuse[:] = np.clip(sim.model.light_diffuse * plan["light"]["diffuse_scale"], 0, 1)
            sim.model.light_pos[:] = sim.model.light_pos + np.asarray(plan["light"]["dpos"])
        if plan.get("cam") or plan.get("light"):
            sim.forward()

    def packet(obs):
        observation, _ = E.prepare_observation(obs, 224)
        return {"full_image": observation["full_image"], "wrist_image": observation["wrist_image"],
                "state": np.asarray(observation["state"], dtype=np.float64),
                "joints": np.asarray(obs["robot0_joint_pos"], dtype=np.float64)}

    def fired():
        h = cur["hooks"]
        f = h["intent"].fired if h.get("intent") is not None else {}
        return f.get("gain", 0), f.get("rate", 0), f.get("ood", 0)

    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            if cur["env"] is not None:
                cur["env"].close()
            conn.send(("closed", None))
            return
        try:
            if cmd == "start":
                plan = payload
                ep.clear(); ep.update(plan=plan, t=0, stats=collections.defaultdict(float), t0=time.time())
                if cur["task_id"] != plan["task_id"]:
                    build(plan["task_id"])
                env, hooks, nominal = cur["env"], cur["hooks"], cur["nominal"]
                q_target = (np.clip(nominal + plan["sigma"] * np.asarray(plan["z"]), cur["lo"], cur["hi"])
                            if plan["kind"] != "none" else nominal.copy())
                p = dict(plan, z=np.asarray(plan["z"]), nominal_noise=np.asarray(plan["nominal_noise"]))
                obs = start_episode(env, hooks, p, q_target, nominal)
                for _ in range(10):   # official num_steps_wait; the state correction acts only here
                    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                ep["stats"]["state_corrected_steps"] = hooks["state"]["moved"] if hooks.get("state") else 0
                conn.send(("obs", {"pkt": packet(obs), "lang": cur["lang"], "t": 0}))
            elif cmd == "chunk":
                env, hooks, st = cur["env"], cur["hooks"], ep["stats"]
                done, obs = False, None
                for a in np.asarray(payload, dtype=np.float64):
                    g0, r0, o0 = fired()
                    obs, _, done, _ = env.step(a.tolist())
                    g1, r1, o1 = fired()
                    ex = hooks["last_exec"]
                    d = np.abs(ex[:6] - a[:6])
                    st["corr_changed_steps"] += float(d.max() > 1e-6)
                    st["corr_abs_sum"] += float(d.mean())
                    st["gain_steps"] += float(g1 > g0); st["rate_steps"] += float(r1 > r0); st["ood_steps"] += float(o1 > o0)
                    ep["t"] += 1
                    if done or ep["t"] >= max_steps:
                        break
                if done or ep["t"] >= max_steps:
                    conn.send(("done", {"success": bool(done), "steps": ep["t"], "stats": dict(st),
                                        "seconds": round(time.time() - ep["t0"], 2)}))
                else:
                    conn.send(("obs", {"pkt": packet(obs), "lang": cur["lang"], "t": ep["t"]}))
        except Exception as exc:   # counted as a failed episode, as the official run_episode does
            import traceback
            conn.send(("done", {"success": False, "steps": ep.get("t", 0), "stats": dict(ep.get("stats", {})),
                                "error": repr(exc), "trace": traceback.format_exc()[-2000:], "seconds": 0.0}))


def wrap_env_nocorr(env, state_cal):
    """Recorder + true-pose hook (+ optional state correction) without the v2 feedback (correction-off ablation)."""
    import numpy as np
    hooks = {"last_exec": None, "true_pose": False, "state": None, "intent": None}
    sim_step = env.step

    def recorded_step(action, _step=sim_step):
        hooks["last_exec"] = np.array(action, dtype=np.float64)
        return _step(action)
    env.step = recorded_step
    inner, raw_set_init = env.env, env.set_init_state

    def true_pose_set_init(*a, _set=raw_set_init, **k):
        obs = _set(*a, **k)
        if not hooks["true_pose"]:
            return obs
        sim, robot = inner.sim, inner.robots[0]
        sim.data.qpos[robot._ref_joint_pos_indexes] = robot.init_qpos
        sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
        sim.forward()
        inner._update_observables(force=True)
        return inner._get_observations()
    env.set_init_state = true_pose_set_init
    if state_cal is not None:
        import state_correction
        env, hooks["state"] = state_correction.wrap(env, state_cal)
    return env, hooks


class EnvPool:
    def __init__(self, n, cfg):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=env_worker, args=(b, w, cfg), daemon=True)
            p.start()
            self.conns.append(a); self.procs.append(p)
            time.sleep(cfg.get("stagger", 0.5))

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None)); c.recv()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=30)


# ----------------------------------------------------------------------------------------------------------------------
# Policy: VLA-Adapter with a fresh LoRA (finetune_pro.py recipe), batched mean of the L1 head with gradients
# ----------------------------------------------------------------------------------------------------------------------
class Policy:
    def __init__(self, args, device="cuda:0"):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
        from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
        from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
        from prismatic.models.action_heads import L1RegressionActionHead
        from prismatic.models.projectors import ProprioProjector
        from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, NUM_TOKENS, PROPRIO_DIM
        from experiments.robot.openvla_utils import find_checkpoint_file
        self.torch, self.device = torch, device
        self.A, self.T, self.NT = ACTION_DIM, NUM_ACTIONS_CHUNK, NUM_TOKENS
        # Register the local classes instead of calling update_auto_map / check_model_logic_mismatch: those rewrite
        # config.json (and leave backups) inside the checkpoint directory, which must stay untouched.
        AutoConfig.register("openvla", OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
        ckpt = args.ckpt
        self.processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=False)
        torch.manual_seed(args.seed)
        vla = AutoModelForVision2Seq.from_pretrained(ckpt, torch_dtype=torch.bfloat16).to(device)
        vla.vision_backbone.set_num_images_in_input(2)
        vla.norm_stats = json.loads((Path(ckpt) / "dataset_statistics.json").read_text())
        key = args.suite if args.suite in vla.norm_stats else f"{args.suite}_no_noops"
        assert key in vla.norm_stats, f"unnorm key for {args.suite} missing in {ckpt}"
        self.unnorm_key = key
        if args.resume_iter_dir:
            vla = PeftModel.from_pretrained(vla, Path(args.resume_iter_dir) / "lora_adapter", is_trainable=True)
        else:   # fresh LoRA on the merged checkpoint, exactly as finetune_pro.py --init_ckpt
            vla = get_peft_model(vla, LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.0,
                                                 target_modules="all-linear", init_lora_weights="gaussian"))
        for name, p in vla.named_parameters():
            if "action_queries" in name:
                p.requires_grad = True
        self.vla = vla
        self.inner = vla.base_model.model
        llm_dim = self.inner.llm_dim
        self.head = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM, use_pro_version=True)
        self.proj = ProprioProjector(llm_dim=llm_dim, proprio_dim=PROPRIO_DIM)
        src = Path(args.resume_iter_dir) if args.resume_iter_dir else None
        for name, mod in (("action_head", self.head), ("proprio_projector", self.proj)):
            path = src / f"{name}.pt" if src else find_checkpoint_file(ckpt, name)
            sd = torch.load(path, weights_only=True, map_location="cpu")
            mod.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
        # Trainable tensors are kept in fp32 (master weights; forward under bf16 autocast). In bf16 an Adam step of
        # ~lr = 5e-6 is below half an ulp of a typical head weight (|w| ~ 6e-3 -> 2.5e-5) and would round to zero.
        tdtype = torch.float32 if args.master_fp32 else torch.bfloat16
        if src and (src / "action_queries.pt").exists():
            self.inner.action_queries.weight.data.copy_(torch.load(src / "action_queries.pt", map_location="cpu"))
        self.head = self.head.to(tdtype).to(device)
        self.proj = self.proj.to(tdtype).to(device)
        for name, p in self.vla.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(tdtype)
        # eval mode throughout (no dropout anywhere; the head's "Training" phase input noise is never used, so the
        # mean that produced a sample and the mean in the update are the same function)
        self.vla.eval(); self.head.eval(); self.proj.eval()
        params = [p for p in self.vla.parameters() if p.requires_grad]
        if not args.freeze_head:
            params += list(self.head.parameters())
        else:
            self.head.requires_grad_(False)
        params += list(self.proj.parameters())
        self.params = params
        self.n_trainable = sum(p.numel() for p in params)
        self.opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        if src and (src / "optimizer.pt").exists():
            self.opt.load_state_dict(torch.load(src / "optimizer.pt", map_location="cpu"))
        st = vla.base_model.model.norm_stats[key]
        self.proprio_stats = st["proprio"]
        self.prompt_cache = {}

    # --- inputs ---------------------------------------------------------------------------------------------------
    def prompt(self, lang):
        if lang not in self.prompt_cache:
            text = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                    f"<|im_start|>user\nWhat action should the robot take to {lang.lower()}?<|im_end|>\n<|im_start|>assistant\n")
            tok = self.processor.tokenizer(text, return_tensors="pt")
            self.prompt_cache[lang] = (text, tok["input_ids"], tok["attention_mask"])
        return self.prompt_cache[lang]

    def image_tensor(self, img):
        """Official get_vla_action preprocessing of one camera image (resize if needed, center crop, processor);
        returns [6, 224, 224] bf16 cpu. The pixel values do not depend on the prompt text."""
        from experiments.robot.openvla_utils import prepare_images_for_vla

        class C:   # minimal cfg for prepare_images_for_vla
            center_crop = True
        im = prepare_images_for_vla([img], C)[0]
        return self.processor("x", im)["pixel_values"][0].to(self.torch.bfloat16)

    def black_tensor(self):
        if not hasattr(self, "_black"):   # a removed camera = all-zero image through the same pipeline (parallel_eval)
            self._black = self.image_tensor(np.zeros((224, 224, 3), dtype=np.uint8))
        return self._black

    def pixel_values(self, full, wrist, lang=None):
        """[12, 224, 224] = external camera then wrist camera, as torch.cat(..., dim=1) in get_vla_action.
        full / wrist: uint8 images or already-processed [6, 224, 224] tensors."""
        f = full if isinstance(full, self.torch.Tensor) else self.image_tensor(full)
        w = wrist if isinstance(wrist, self.torch.Tensor) else self.image_tensor(wrist)
        return self.torch.cat([f, w], dim=0)

    def norm_proprio(self, state):
        from experiments.robot.openvla_utils import normalize_proprio
        return normalize_proprio(np.asarray(state, dtype=np.float64), self.proprio_stats).astype(np.float32)

    # --- batched mean -----------------------------------------------------------------------------------------------
    def mean(self, lang, pv, proprio, return_feat=False):
        """Normalized action-chunk mean [B, 8, 7] (float32) for B queries sharing one instruction. Same computation as
        OpenVLAForActionPrediction.predict_action (minivlm path), generalized from batch size 1 to B.
        return_feat: also return the critic feature [B, llm_dim] (float32, detached) = mean over the action-query
        tokens of the last LLM layer, read off the same forward (mu is unchanged)."""
        torch, m = self.torch, self.inner
        from prismatic.vla.constants import IGNORE_INDEX
        B = pv.shape[0]
        _, ids, am = self.prompt(lang)
        ids = ids.to(self.device).expand(B, -1).contiguous(); am = am.to(self.device).expand(B, -1).contiguous()
        labels = torch.full_like(ids, IGNORE_INDEX)
        P = ids.shape[-1] - 1
        # autocast_cache: True (torch default) everywhere except SAO, whose rollout thread and learner run forwards
        # concurrently; torch's autocast cast-cache is process-global, so a cast made by one thread (inference mode,
        # possibly of pre-step weights) must not be reused by the other.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=getattr(self, "autocast_cache", True)):
            ids2, am2 = m._prepare_input_for_action_prediction(ids, am)
            labels = m._prepare_labels_for_action_prediction(labels, ids2)
            emb = m.get_input_embeddings()(ids2)
            mask = m._process_action_masks(labels)
            lang_emb = emb[~mask].reshape(B, -1, emb.shape[2])
            patches = m._process_vision_features(pv.to(self.device, torch.bfloat16), lang_emb, False)
            NP = m.vision_backbone.get_num_patches() * m.vision_backbone.get_num_images_in_input()
            q = m.action_queries.weight.to(emb.dtype).unsqueeze(0).repeat(B, 1, 1)
            emb = m._replace_input_embeddings(emb.clone(), mask, q)
            mm, mma = m._build_multimodal_attention(emb, patches, am2)
            out = m.language_model(input_ids=None, attention_mask=mma, position_ids=None, past_key_values=None,
                                   inputs_embeds=mm, labels=None, use_cache=False, output_attentions=False,
                                   output_hidden_states=True, return_dict=True)
            hs = []
            for h in out.hidden_states:
                act = h[:, NP + P: NP + P + self.NT, :].reshape(B, 1, self.NT, -1).to(torch.bfloat16)
                hs.append(torch.cat((h[:, :NP].reshape(B, 1, NP, -1), act), 2))
            hs = torch.cat(hs, dim=1)
            mu = self.head.predict_action(hs, proprio=torch.as_tensor(proprio, device=self.device), proprio_projector=self.proj)
        if return_feat:
            feat = out.hidden_states[-1][:, NP + P: NP + P + self.NT, :].detach().float().mean(1)
            return mu.reshape(B, self.T, self.A).float(), feat
        return mu.reshape(B, self.T, self.A).float()

    def unnormalize(self, a_norm):
        return self.inner._unnormalize_actions(a_norm, self.unnorm_key)

    # --- checkpoint -------------------------------------------------------------------------------------------------
    def save(self, d, with_optimizer=False):
        torch = self.torch
        d = Path(d)
        d.mkdir(parents=True, exist_ok=False)   # never overwrite an iteration directory
        self.vla.save_pretrained(d / "lora_adapter")
        torch.save(self.head.state_dict(), d / "action_head.pt")
        torch.save(self.proj.state_dict(), d / "proprio_projector.pt")
        # action_queries is trained (requires_grad on the base model) but is not part of the LoRA adapter file
        torch.save(self.inner.action_queries.weight.detach().cpu(), d / "action_queries.pt")
        if with_optimizer:
            torch.save(self.opt.state_dict(), d / "optimizer.pt")


# ----------------------------------------------------------------------------------------------------------------------
# Rollouts
# ----------------------------------------------------------------------------------------------------------------------
def consensus_choice(cal, mean_infl):
    """Same decision rule as parallel_eval.py --consensus (running mean of per-camera influence)."""
    if cal.get("rule") == "ratio":
        if mean_infl[1] > cal["min_influence"] and mean_infl[1] / max(mean_infl[0], 1e-6) > cal["theta_ratio_external_bad"]:
            return 1
        if mean_infl[0] > cal["min_influence"] and mean_infl[0] / max(mean_infl[1], 1e-6) > cal["theta_ratio_wrist_bad"]:
            return 2
        return 0
    if mean_infl[1] > cal["theta_external_bad"]:
        return 1
    if mean_infl[0] > cal["theta_wrist_bad"]:
        return 2
    return 0


def sample_noise(shape, sig, dist, gen):
    """Exploration noise with per-dimension std sig: Gaussian, or Laplace with the same std (b = sig / sqrt 2)."""
    import torch
    if dist == "laplace":
        u = torch.rand(shape, generator=gen) - 0.5
        return -(sig / np.sqrt(2.0)) * torch.sign(u) * torch.log1p(-2 * u.abs().clamp(max=0.5 - 1e-7))
    return sig * torch.randn(shape, generator=gen)


def run_rollouts(policy, pool, jobs, args, sigma, gen, record=True):
    """jobs: list of dicts {plan, member}. Returns one result per job (same order): success, steps, stats and, if
    record, the per-query samples (pixel values actually fed to the policy, normalized proprio, mu_old, sampled a,
    number of executed actions). Policy queries of all workers waiting at the same time are batched per instruction."""
    import torch
    from multiprocessing.connection import wait
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    cons_cal = json.loads(Path(args.consensus).read_text()) if args.consensus else None
    H = args.exec_horizon
    sig = torch.as_tensor(sigma, dtype=torch.float32)          # [7] per action dimension (normalized units)
    pending = collections.deque(range(len(jobs)))
    results = [None] * len(jobs)
    state = {}                                                  # worker -> job state
    free = list(range(len(pool.conns)))
    timing = collections.defaultdict(float)

    def assign(w):
        cur_task = state.get(("task", w))
        pick = next((i for i in pending if jobs[i]["plan"]["task_id"] == cur_task), None)
        if pick is None:
            pick = pending[0]
        pending.remove(pick)
        state[w] = {"job": pick, "samples": [], "infl_sum": np.zeros(2), "infl_n": 0, "choices": [0, 0, 0]}
        state[("task", w)] = jobs[pick]["plan"]["task_id"]
        pool.conns[w].send(("start", jobs[pick]["plan"]))

    for w in list(free):
        if pending:
            assign(w); free.remove(w)
    outstanding = {w for w in range(len(pool.conns)) if w in state}
    while outstanding:
        t0 = time.time()
        ready = wait([pool.conns[w] for w in outstanding])
        rest = [pool.conns[w] for w in outstanding if pool.conns[w] not in ready]
        more = wait(rest, timeout=args.batch_wait) if rest else []
        ready = set(ready) | set(more)
        timing["env_wait"] += time.time() - t0
        queries = []
        for w in list(outstanding):
            if pool.conns[w] not in ready:
                continue
            kind, msg = pool.conns[w].recv()
            st = state[w]
            if kind == "done":
                job = jobs[st["job"]]
                results[st["job"]] = {"plan": job["plan"], "member": job["member"], "success": msg["success"],
                                      "steps": msg["steps"], "stats": msg["stats"], "seconds": msg["seconds"],
                                      "consensus_choices": st["choices"], "samples": st["samples"],
                                      **({"error": msg["error"], "trace": msg.get("trace")} if "error" in msg else {})}
                del state[w]
                outstanding.discard(w)
                if pending:
                    assign(w); outstanding.add(w)
            else:
                queries.append((w, msg))
        if not queries:
            continue
        # ---- batched policy query, grouped by instruction ----
        t1 = time.time()
        by_lang = collections.defaultdict(list)
        for w, msg in queries:
            by_lang[msg["lang"]].append((w, msg))
        for lang, items in by_lang.items():
            pvs, props = [], []
            for w, msg in items:
                pk = msg["pkt"]
                f6, w6 = policy.image_tensor(pk["full_image"]), policy.image_tensor(pk["wrist_image"])
                pv = policy.pixel_values(f6, w6)
                if cons_cal is not None:   # view consensus: full / no external / no wrist, as parallel_eval --consensus
                    blk = policy.black_tensor()
                    pvs += [pv, policy.pixel_values(blk, w6), policy.pixel_values(f6, blk)]
                    props += [policy.norm_proprio(pk["state"])] * 3
                else:
                    pvs.append(pv); props.append(policy.norm_proprio(pk["state"]))
            pv_b = torch.stack(pvs); pr_b = np.stack(props)
            timing["preprocess"] += time.time() - t1; t2 = time.time()
            with torch.inference_mode():
                mus = torch.cat([policy.mean(lang, pv_b[i:i + args.infer_batch], pr_b[i:i + args.infer_batch])
                                 for i in range(0, len(pvs), args.infer_batch)]).cpu()
            torch.cuda.synchronize(); timing["forward"] += time.time() - t2; timing["forward_rows"] += len(pvs)
            nv = 3 if cons_cal is not None else 1
            for j, (w, msg) in enumerate(items):
                st = state[w]
                choice = 0
                if cons_cal is not None:
                    un = policy.unnormalize(mus[3 * j: 3 * j + 3].numpy())   # [3, 8, 7] unnormalized, as get_action
                    infl = np.array([np.abs(un[0, :, :6] - un[1, :, :6]).mean(), np.abs(un[0, :, :6] - un[2, :, :6]).mean()])
                    st["infl_sum"] += infl; st["infl_n"] += 1
                    choice = consensus_choice(cons_cal, st["infl_sum"] / st["infl_n"])
                    st["choices"][choice] += 1
                mu = mus[nv * j + choice]                                          # [8, 7]
                a = mu + sample_noise(mu.shape, sig, args.dist, gen) if sigma.max() > 0 else mu.clone()
                n_exec = min(H, args.max_steps - msg["t"])
                if record:
                    st["samples"].append({"pv": pvs[nv * j + choice], "proprio": props[nv * j + choice],
                                          "mu_old": mu.numpy().astype(np.float32), "a": a.numpy().astype(np.float32),
                                          "n_exec": int(n_exec), "lang": lang})
                env_actions = []
                for h, act in enumerate(policy.unnormalize(a.numpy())[:n_exec]):
                    act = invert_gripper_action(normalize_gripper_action(np.asarray(act, dtype=np.float64), binarize=True))
                    env_actions.append(act)
                pool.conns[w].send(("chunk", np.stack(env_actions)))
        timing["policy"] += time.time() - t1
    return results, dict(timing)


# ----------------------------------------------------------------------------------------------------------------------
# Rewards, advantages, update
# ----------------------------------------------------------------------------------------------------------------------
def reward_of(r, args):
    """Binary success, optionally minus small a-priori-fixed shaping terms, each in [0, 1] and scaled by its coefficient
    (coefficients < 1 so a success always outranks a failure):
      effort  mean |executed - policy| over the arm dims and policy steps (how much the v2 correction changed the
              commands), clipped to [0, 1];
      ood     share of policy steps on which the joint OOD gate froze the correction (arm outside the training-demo
              joint region, where the correction's forward model is not trusted)."""
    steps = max(r["steps"], 1)
    st = r["stats"]
    effort = min(st.get("corr_abs_sum", 0.0) / steps, 1.0)
    ood = st.get("ood_steps", 0.0) / steps
    return float(r["success"]) - args.effort_coef * effort - args.ood_coef * ood, effort, ood


def advantages(results, args):
    groups = collections.defaultdict(list)
    for i, r in enumerate(results):
        groups[(r["plan"]["stream"], r["plan"]["index"])].append(i)
    adv = np.zeros(len(results)); useful = 0
    for idx in groups.values():
        R = np.array([results[i]["reward"] for i in idx])
        if R.max() - R.min() < 1e-9:
            continue   # no learning signal in this group (all succeeded / all failed with equal shaping)
        useful += 1
        A = R - R.mean()                                 # Dr.GRPO: no per-group std normalisation (keeps shaping small)
        if args.adv_norm == "std":
            A = A / (R.std() + 1e-6)
        adv[idx] = A
    return adv, useful, len(groups)


def update(policy, results, adv, args, sigma, step_budget=None):
    """PPO-clipped surrogate per action element over all recorded queries of rollouts with nonzero advantage.
    Micro-batches hold queries of one instruction (identical prompt -> no padding); one optimizer step every
    --samples_per_step queries. Returns metrics."""
    import torch
    samples, n_eps = [], 0
    for i, r in enumerate(results):
        if abs(adv[i]) < 1e-12 or not r["samples"]:
            continue
        n_eps += 1
        for s in r["samples"]:
            s["w_ep"] = 1.0 / len(r["samples"])   # episode-mean weight (failed rollouts are ~2x longer)
            samples.append((s, float(adv[i])))
    if not samples:
        return {"n_samples": 0, "opt_steps": 0}
    w_scale = len(samples) / n_eps   # keeps the episode-mean loss on the token-mean scale
    sig = torch.as_tensor(sigma, dtype=torch.float32, device=policy.device)
    rng = np.random.default_rng([args.seed, 7, len(samples)])
    m = collections.defaultdict(list)
    opt_steps = 0

    def partition():
        """Micro-batches of one instruction (identical prompt, no padding), built in shuffled order."""
        order = rng.permutation(len(samples))
        by_lang, micro = collections.defaultdict(list), []
        for k in order:
            s = samples[k][0]
            by_lang[s["lang"]].append(k)
            if len(by_lang[s["lang"]]) == args.micro_batch:
                micro.append(by_lang.pop(s["lang"]))
        micro += [v for v in by_lang.values() if v]
        rng.shuffle(micro)
        return micro

    micro0 = partition()
    if args.recompute_old:
        # bf16 means depend slightly on batch composition once the LoRA is nonzero; recomputing mu_old with the
        # learner's own micro-batches makes the first-step ratio exactly 1 (as veRL's old-log-prob recomputation).
        dev = []
        with torch.inference_mode():
            for mb in micro0:
                S = [samples[k][0] for k in mb]
                mu = policy.mean(S[0]["lang"], torch.stack([s["pv"] for s in S]), np.stack([s["proprio"] for s in S])).cpu().numpy()
                for s, mu_k in zip(S, mu):
                    n = s["n_exec"]
                    dev.append(float(np.abs(mu_k[:n] - s["mu_old"][:n]).max()))
                    s["mu_old"] = mu_k.astype(np.float32)
        m["rollout_vs_learner_mu_maxdev"].append(float(np.max(dev)))
    for epoch in range(args.ppo_epochs):
        micro = micro0 if epoch == 0 else partition()
        acc, first = 0, (epoch == 0)
        policy.opt.zero_grad(set_to_none=True)
        for mb in micro:
            S = [samples[k][0] for k in mb]
            A = torch.tensor([samples[k][1] for k in mb], device=policy.device)
            pv = torch.stack([s["pv"] for s in S]); pr = np.stack([s["proprio"] for s in S])
            mu = policy.mean(S[0]["lang"], pv, pr)                                              # [b, 8, 7]
            a = torch.as_tensor(np.stack([s["a"] for s in S]), device=policy.device)
            mu_old = torch.as_tensor(np.stack([s["mu_old"] for s in S]), device=policy.device)
            n_exec = torch.tensor([s["n_exec"] for s in S], device=policy.device)
            valid = (torch.arange(mu.shape[1], device=policy.device)[None, :] < n_exec[:, None]).float()  # [b, 8]
            valid = valid[:, :, None].expand_as(mu)
            if args.dist == "laplace":
                b_ = sig / np.sqrt(2.0)   # same std as the Gaussian
                logp, logp_old = -(a - mu).abs() / b_, -(a - mu_old).abs() / b_
            else:
                logp, logp_old = -0.5 * ((a - mu) / sig) ** 2, -0.5 * ((a - mu_old) / sig) ** 2
            log_ratio = (logp - logp_old).clamp(-20, 20)
            ratio = log_ratio.exp()
            Ab = A[:, None, None]
            surr = torch.minimum(ratio * Ab, ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps_high) * Ab)
            n_valid = valid.sum().clamp_min(1)
            if args.loss_agg == "episode":   # each rollout contributes equally, whatever its length
                W = torch.tensor([s["w_ep"] * w_scale for s in S], device=policy.device)
                per_sample = (surr * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
                loss = -(per_sample * W).mean()
            else:                            # token-level mean (GRPO / DAPO style)
                loss = -(surr * valid).sum() / n_valid
            if args.anchor_coef > 0:   # optional L2 pull of the mean towards the rollout-time mean (trust region)
                loss = loss + args.anchor_coef * (((mu - mu_old) / sig) ** 2 * valid).sum() / n_valid
            (loss * len(mb) / args.samples_per_step).backward()
            with torch.no_grad():
                vm = valid.bool()
                m["loss"].append(loss.item())
                m["ratio_mean"].append(ratio[vm].mean().item()); m["ratio_max"].append(ratio[vm].max().item())
                m["clipfrac"].append(((ratio[vm] - 1).abs() > args.clip_eps).float().mean().item())
                m["approx_kl"].append(((ratio[vm] - 1) - log_ratio[vm]).mean().item())
                m["mu_shift"].append(((mu - mu_old).abs()[vm]).mean().item())
                if first and opt_steps == 0:
                    m["ratio_dev_first_mb"].append((ratio[vm] - 1).abs().max().item())
            acc += len(mb)
            if acc >= args.samples_per_step:
                gn = torch.nn.utils.clip_grad_norm_(policy.params, args.max_grad_norm)
                m["grad_norm"].append(float(gn))
                policy.opt.step(); policy.opt.zero_grad(set_to_none=True)
                opt_steps += 1; acc = 0
                if step_budget is not None and opt_steps >= step_budget:
                    break
        if acc > 0 and not (step_budget is not None and opt_steps >= step_budget):   # remainder of the epoch
            gn = torch.nn.utils.clip_grad_norm_(policy.params, args.max_grad_norm)
            m["grad_norm"].append(float(gn))
            policy.opt.step(); policy.opt.zero_grad(set_to_none=True)
            opt_steps += 1
        if step_budget is not None and opt_steps >= step_budget:
            break
    out = {k: float(np.mean(v)) for k, v in m.items()}
    if m.get("rollout_vs_learner_mu_maxdev"):
        out["rollout_vs_learner_mu_maxdev"] = float(np.max(m["rollout_vs_learner_mu_maxdev"]))
    out["ratio_max"] = float(np.max(m["ratio_max"])) if m["ratio_max"] else None
    out.update(n_samples=len(samples), opt_steps=opt_steps)
    return out


def summarize_results(results):
    out = {"n": len(results), "success": float(np.mean([r["success"] for r in results])) if results else None,
           "errors": sum("error" in r for r in results)}
    for k in KINDS:
        v = [r["success"] for r in results if r["plan"]["kind"] == k]
        if v:
            out[f"success_{k}"] = [round(float(np.mean(v)), 4), len(v)]
    for fam in ("cam", "light"):
        v = [r["success"] for r in results if r["plan"].get(fam)]
        if v:
            out[f"success_{fam}"] = [round(float(np.mean(v)), 4), len(v)]
    steps = sum(r["steps"] for r in results) or 1
    out["corr_changed_frac"] = round(sum(r["stats"].get("corr_changed_steps", 0) for r in results) / steps, 4)
    out["ood_frac"] = round(sum(r["stats"].get("ood_steps", 0) for r in results) / steps, 4)
    out["mean_steps"] = round(steps / max(len(results), 1), 1)
    cc = np.sum([r.get("consensus_choices", [0, 0, 0]) for r in results], axis=0)
    if cc.sum():
        out["consensus_full_noext_nowrist"] = (cc / cc.sum()).round(3).tolist()
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------------------------------------------------
def train(args):
    if getattr(args, "algo", "grpo") == "sao":
        return train_sao(args)
    import torch
    from libero.libero import benchmark
    import experiments.robot.libero.run_libero_eval as E
    out = Path(args.out)
    if (out / "log.jsonl").exists() and not args.resume_iter_dir:
        raise SystemExit(f"{out} already holds a run (log.jsonl); refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / ("meta.json" if not args.resume_iter_dir else f"meta_resume_{int(time.time())}.json")
    with open(meta_path, "x") as f:
        json.dump({**vars(args), "data_rule": "env.reset() scenes of the suite's TRAINING tasks; perturbations sampled "
                   "here; no LIBERO init-state files, no LIBERO-Plus"}, f, indent=1)
    n_tasks = benchmark.get_benchmark_dict()[args.suite]().n_tasks
    args.max_steps = E.TASK_MAX_STEPS[args.suite]
    sigma = np.full(7, args.sigma, dtype=np.float32); sigma[6] = args.sigma_gripper
    t0 = time.time()
    policy = Policy(args)
    print(f"[rl] policy loaded in {time.time() - t0:.1f}s, trainable params {policy.n_trainable / 1e6:.1f}M, "
          f"unnorm_key={policy.unnorm_key}", flush=True)
    pool = EnvPool(args.workers, {"suite": args.suite, "feedback_cal": args.feedback_cal, "state_cal": args.state_cal,
                                  "threads": args.threads, "stagger": args.stagger})
    log = open(out / "log.jsonl", "a")
    start_iter = args.start_iter
    cur_state = None
    if args.resume_iter_dir and (Path(args.resume_iter_dir) / "curriculum.json").exists():
        cur_state = json.loads((Path(args.resume_iter_dir) / "curriculum.json").read_text())
    cur = Curriculum(args, n_tasks, cur_state)
    try:
        if args.check_mean:
            check_mean(policy, args)
        for it in range(start_iter, start_iter + args.iters):
            row = {"iter": it, "t": round(time.time(), 1)}
            torch.cuda.reset_peak_memory_stats()
            # ---- evaluation hook: deterministic policy on held-out TRAINING-task seeds (stream 1) ----
            if args.eval_every and it % args.eval_every == 0 and args.eval_episodes:
                te = time.time()
                jobs = [{"plan": make_plan(args, 1, i, n_tasks), "member": 0} for i in range(args.eval_episodes)]
                res, _ = run_rollouts(policy, pool, jobs, args, np.zeros(7, np.float32), torch.Generator().manual_seed(0),
                                      record=False)
                row["eval"] = summarize_results(res); row["eval"]["seconds"] = round(time.time() - te, 1)
                print(f"[rl] iter {it} eval {json.dumps(row['eval'])}", flush=True)
            # ---- rollouts: G groups x K members (same plan, different exploration noise) ----
            tr = time.time()
            plans = cur.draw(args.groups, it)
            jobs = [{"plan": plan, "member": k} for plan in plans for k in range(args.group_size)]
            gen = torch.Generator().manual_seed(args.seed * 7919 + it)
            results, timing = run_rollouts(policy, pool, jobs, args, sigma, gen, record=True)
            row["rollout_seconds"] = round(time.time() - tr, 1); row["rollout_timing"] = {k: round(v, 1) for k, v in timing.items()}
            for r in results:
                r["reward"], r["effort"], r["ood"] = reward_of(r, args)
            cur.update(results)
            row["curriculum_next_index"] = cur.next_index
            adv, useful, n_groups = advantages(results, args)
            row["train"] = summarize_results(results)
            row["reward_mean"] = round(float(np.mean([r["reward"] for r in results])), 4)
            row["effort_mean"] = round(float(np.mean([r["effort"] for r in results])), 4)
            row["useful_groups"] = [useful, n_groups]
            row["adv_abs_mean"] = round(float(np.abs(adv).mean()), 4)
            row["n_queries"] = sum(len(r["samples"]) for r in results)
            errs = [r for r in results if "error" in r]
            if errs:
                row["first_error"] = errs[0]["error"]; print(errs[0].get("trace", ""), flush=True)
            # ---- update ----
            tu = time.time()
            row["peak_gpu_mem_rollout_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            torch.cuda.reset_peak_memory_stats()
            upd = update(policy, results, adv, args, sigma, step_budget=args.max_opt_steps_per_iter or None)
            row["update"] = upd; row["update_seconds"] = round(time.time() - tu, 1)
            row["peak_gpu_mem_update_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            row["iter_seconds"] = round(time.time() - tr, 1)
            if args.save_every and (it + 1) % args.save_every == 0:
                policy.save(out / f"iter_{it + 1:04d}", with_optimizer=args.save_optimizer)
                with open(out / f"iter_{it + 1:04d}" / "curriculum.json", "x") as f:
                    json.dump(cur.state(), f)
            if args.dump_results:
                with open(out / f"rollouts_{it:04d}.jsonl", "x") as f:
                    for r, A in zip(results, adv):
                        f.write(json.dumps({k: v for k, v in r.items() if k not in ("samples", "trace")} | {"adv": float(A),
                                            "n_queries": len(r["samples"])}) + "\n")
            log.write(json.dumps(row) + "\n"); log.flush()
            print(f"[rl] iter {it} " + json.dumps({k: row[k] for k in row if k not in ("t",)}), flush=True)
            del results
    finally:
        pool.close()


def check_mean(policy, args):
    """Sanity check: the batched mean equals the official predict_action path on a few random-image queries."""
    import torch
    lang = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    rng = np.random.default_rng(0)
    pvs, props = [], []
    for _ in range(3):
        full = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8); wrist = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
        pvs.append(policy.pixel_values(full, wrist, lang)); props.append(policy.norm_proprio(rng.normal(0, 0.1, 8)))
    with torch.inference_mode():
        mu = policy.mean(lang, torch.stack(pvs), np.stack(props)).cpu().numpy()
        text, ids, am = policy.prompt(lang)
        diffs = []
        aq = policy.inner.action_queries.weight
        aq_master = aq.data
        aq.data = aq_master.to(torch.bfloat16)   # the official path indexes the bf16 embeddings with it
        for i in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):   # fp32 master head/proprio weights
                act, _ = policy.inner.predict_action(input_ids=ids.to(policy.device), attention_mask=am.to(policy.device),
                                                     pixel_values=pvs[i][None].to(policy.device), unnorm_key=policy.unnorm_key,
                                                     proprio=props[i], proprio_projector=policy.proj, action_head=policy.head)
            diffs.append(float(np.abs(policy.unnormalize(mu[i]) - act).max()))
        aq.data = aq_master
    print(f"[rl] check_mean: max |batched - official| per query (unnormalized) = {np.round(diffs, 5).tolist()}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# SAO: single-rollout asynchronous optimization (--algo sao; Hou et al., arXiv 2607.07508)
# ----------------------------------------------------------------------------------------------------------------------
class ValueHead:
    """Critic: LayerNorm -> Linear(d, H) -> GELU -> Linear(H, H) -> GELU -> Linear(H, 1), fp32, on
    x = [action-query feature of the last LLM layer (llm_dim), normalized proprio (8), t / max_steps (1)].
    The feature is read off the behaviour forward at rollout time (stop-gradient), so the critic never changes the
    policy's parameters and a critic step costs no VLA forward. t / max_steps is a critic-only input: with it the
    time-limit end of an episode is a Markov terminal state."""

    def __init__(self, args, in_dim, device="cuda:0"):
        import torch
        self.torch, self.device, self.args = torch, device, args
        g = torch.Generator().manual_seed(args.seed + 17)
        H = args.value_hidden
        net = torch.nn.Sequential(torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, H), torch.nn.GELU(),
                                  torch.nn.Linear(H, H), torch.nn.GELU(), torch.nn.Linear(H, 1))
        with torch.no_grad():   # deterministic init, independent of the global torch RNG
            for mod in net:
                if isinstance(mod, torch.nn.Linear):
                    torch.nn.init.kaiming_uniform_(mod.weight, a=5 ** 0.5, generator=g)
                    mod.bias.zero_()
        self.net = net.to(device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=args.value_lr, weight_decay=0.0)
        src = Path(args.resume_iter_dir) if args.resume_iter_dir else None
        if src and (src / "value_head.pt").exists():
            self.net.load_state_dict(torch.load(src / "value_head.pt", map_location="cpu"))
            if (src / "value_optimizer.pt").exists():
                self.opt.load_state_dict(torch.load(src / "value_optimizer.pt", map_location="cpu"))

    def inputs(self, samples):
        return np.stack([np.concatenate([s["feat"], s["proprio"], [s["t"] / self.args.max_steps]]) for s in samples]
                        ).astype(np.float32)

    def predict(self, x):
        torch = self.torch
        with torch.no_grad():
            return self.net(torch.as_tensor(x, device=self.device)).squeeze(-1).cpu().numpy().astype(np.float64)

    def steps(self, x, y, k):
        """k full-batch MSE steps on (x, y); returns the batch MSE before and after (same data)."""
        torch = self.torch
        X, Y = torch.as_tensor(x, device=self.device), torch.as_tensor(y, dtype=torch.float32, device=self.device)
        before = float(((self.predict(x) - y) ** 2).mean())
        for _ in range(k):
            loss = ((self.net(X).squeeze(-1) - Y) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        return before, float(((self.predict(x) - y) ** 2).mean())

    def save(self, d, with_optimizer=False):
        self.torch.save(self.net.state_dict(), Path(d) / "value_head.pt")
        if with_optimizer:
            self.torch.save(self.opt.state_dict(), Path(d) / "value_optimizer.pt")


def sao_advantages(batch, value, args):
    """Chunk-level MDP: decision t = query t of the episode (one executed chunk); reward 0 on every decision except
    the last, which gets the episode's reward_of value (0/1 by default). Every episode end is terminal (success; time
    limit, visible to the critic through t / max_steps; worker error = failure), so V(s_T) = 0.
    Policy advantages: GAE(gamma, lambda_l) with the length-adaptive lambda_l = 1 - 1 / (alpha * l), l = number of
    decisions of the trajectory. Critic targets: lambda_critic = 1, i.e. discounted Monte-Carlo returns.
    No batch whitening of the advantages (none in the paper; rewards are already on a 0/1 scale)."""
    advs, xs, rets, vals, lams = [], [], [], [], []
    for r in batch:
        T = len(r["samples"])
        if T == 0:
            advs.append(np.zeros(0)); xs.append(None); rets.append(np.zeros(0)); vals.append(np.zeros(0)); continue
        x = value.inputs(r["samples"]); v = value.predict(x)
        lam = max(0.0, 1.0 - 1.0 / (args.sao_alpha * T))
        A, G = np.zeros(T), np.zeros(T)
        last, g = 0.0, 0.0
        for t in reversed(range(T)):
            rew = r["reward"] if t == T - 1 else 0.0
            v_next = v[t + 1] if t + 1 < T else 0.0
            last = rew + args.gamma * v_next - v[t] + args.gamma * lam * last
            g = rew + args.gamma * g
            A[t], G[t] = last, g
        advs.append(A); xs.append(x); rets.append(G); vals.append(v); lams.append(lam)
    flat = np.concatenate(advs) if advs else np.zeros(0)
    fv = np.concatenate(vals) if vals else np.zeros(0)
    stats = {"adv_mean": round(float(flat.mean()), 5) if len(flat) else None,
             "adv_std": round(float(flat.std()), 5) if len(flat) else None,
             "adv_absmax": round(float(np.abs(flat).max()), 5) if len(flat) else None,
             "adv_finite": bool(np.all(np.isfinite(flat))), "n_decisions": int(len(flat)),
             "value_mean": round(float(fv.mean()), 4) if len(fv) else None,
             "lambda_mean": round(float(np.mean(lams)), 4) if lams else None}
    return advs, xs, rets, stats


def sao_update(policy, batch, advs, args, sigma, version, lock):
    """One policy step on a batch of trajectories. Per action element: r = exp(log pi_theta(a|s) - log pi_b(a|s)) with
    pi_b = the behaviour policy stored at rollout time (mu_old of THAT forward, never recomputed);
    f(r) = r if 1 - eps_low < r < 1 + eps_high else 0; loss = -E[ sg(f(r)) * A * log pi_theta(a|s) ], so the gradient
    is A * grad r inside the band and exactly 0 for masked elements. Aggregation as the paper's 1/|y| sum_t: mean over
    the trajectory's executed action elements (per-query mean, then mean over the trajectory's queries), then mean over
    trajectories. Gradients of all micro-batches accumulate into ONE optimizer step (taken under the policy lock, so
    a concurrent rollout forward sees either the old or the new weights, never a mix)."""
    import torch
    samples, n_eps = [], 0
    for r, A in zip(batch, advs):
        if not r["samples"]:
            continue
        n_eps += 1
        for s, a_q in zip(r["samples"], A):
            samples.append((s, float(a_q), 1.0 / len(r["samples"])))
    if not samples:
        return {"n_samples": 0, "opt_steps": 0}
    sig = torch.as_tensor(sigma, dtype=torch.float32, device=policy.device)
    rng = np.random.default_rng([args.seed, 13, version, len(samples)])
    order = rng.permutation(len(samples))
    by_lang, micro = collections.defaultdict(list), []
    for k in order:   # micro-batches of one instruction (identical prompt, no padding)
        lang = samples[k][0]["lang"]
        by_lang[lang].append(k)
        if len(by_lang[lang]) == args.micro_batch:
            micro.append(by_lang.pop(lang))
    micro += [v for v in by_lang.values() if v]
    m = collections.defaultdict(list)
    tot = collections.defaultdict(float)
    policy.opt.zero_grad(set_to_none=True)
    for mb in micro:
        S = [samples[k][0] for k in mb]
        A = torch.tensor([samples[k][1] for k in mb], device=policy.device)
        W = torch.tensor([samples[k][2] / n_eps for k in mb], device=policy.device)
        mu = policy.mean(S[0]["lang"], torch.stack([s["pv"] for s in S]), np.stack([s["proprio"] for s in S]))
        a = torch.as_tensor(np.stack([s["a"] for s in S]), device=policy.device)
        mu_b = torch.as_tensor(np.stack([s["mu_old"] for s in S]), device=policy.device)
        n_exec = torch.tensor([s["n_exec"] for s in S], device=policy.device)
        valid = (torch.arange(mu.shape[1], device=policy.device)[None, :] < n_exec[:, None]).float()
        valid = valid[:, :, None].expand_as(mu)
        if args.dist == "laplace":
            b_ = sig / np.sqrt(2.0)
            logp, logp_b = -(a - mu).abs() / b_, -(a - mu_b).abs() / b_
        else:
            logp, logp_b = -0.5 * ((a - mu) / sig) ** 2, -0.5 * ((a - mu_b) / sig) ** 2
        log_ratio = (logp.detach() - logp_b).clamp(-20, 20)
        ratio = log_ratio.exp()
        keep = ((ratio > 1 - args.sao_eps_low) & (ratio < 1 + args.sao_eps_high)).float() * valid
        f = ratio * keep                                                     # detached: sg(f(r))
        per_sample = (f * A[:, None, None] * logp * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
        loss = -(per_sample * W).sum()
        loss.backward()
        with torch.no_grad():
            vm = valid.bool()
            stale = torch.tensor([version - s["ver"] for s in S], device=policy.device)[:, None, None].expand_as(mu)
            r_, st_ = ratio[vm], stale[vm]
            tot["n"] += vm.sum().item()
            tot["masked"] += (vm & ~keep.bool()).sum().item()
            tot["masked_low"] += (r_ <= 1 - args.sao_eps_low).sum().item()
            tot["masked_high"] += (r_ >= 1 + args.sao_eps_high).sum().item()
            tot["loss"] += loss.item()
            m["ratio_mean"].append(r_.mean().item()); m["ratio_max"].append(r_.max().item()); m["ratio_min"].append(r_.min().item())
            m["approx_kl"].append(((r_ - 1) - log_ratio[vm]).mean().item())
            m["mu_shift"].append(((mu.detach() - mu_b).abs()[vm]).mean().item())
            if (st_ == 0).any():   # fresh decisions: ratio deviation = rollout-vs-learner batch-composition noise only
                m["ratio_dev_stale0"].append((r_[st_ == 0] - 1).abs().max().item())
    gn = torch.nn.utils.clip_grad_norm_(policy.params, args.max_grad_norm)
    with lock:
        policy.opt.step()
    policy.opt.zero_grad(set_to_none=True)
    stale_all = np.array([version - s["ver"] for s, _, _ in samples])
    out = {"loss": tot["loss"], "grad_norm": float(gn), "n_samples": len(samples), "opt_steps": 1,
           "masked_frac": tot["masked"] / max(tot["n"], 1), "masked_low_frac": tot["masked_low"] / max(tot["n"], 1),
           "masked_high_frac": tot["masked_high"] / max(tot["n"], 1),
           "ratio_mean": float(np.mean(m["ratio_mean"])), "ratio_max": float(np.max(m["ratio_max"])),
           "ratio_min": float(np.min(m["ratio_min"])), "approx_kl": float(np.mean(m["approx_kl"])),
           "mu_shift": float(np.mean(m["mu_shift"])),
           "staleness_mean": float(stale_all.mean()), "staleness_max": int(stale_all.max()),
           "staleness0_frac": float((stale_all == 0).mean())}
    if m["ratio_dev_stale0"]:
        out["ratio_dev_stale0_max"] = float(np.max(m["ratio_dev_stale0"]))
    return out


def sao_rollout_thread(policy, pool, args, sigma, cur, ctl):
    """Rollout side of SAO (background thread; the only user of the env pool). Keeps every env worker busy with
    single rollouts of freshly drawn plans, queries the CURRENT weights (each batched forward is issued under the
    policy lock and stamped with the policy version), stores per decision the behaviour mean / sample / version /
    critic feature, and appends each finished trajectory to the FIFO buffer. Back-pressure: no new episode starts
    while the buffer already holds --sao_buffer_max trajectories (bounds staleness). Evaluation requests from the
    learner are served between episodes (drain in-flight episodes, deterministic eval rollouts, resume)."""
    import traceback
    import torch
    from multiprocessing.connection import wait
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    try:
        cons_cal = json.loads(Path(args.consensus).read_text()) if args.consensus else None
        nv = 3 if cons_cal is not None else 1
        H, total, B = args.exec_horizon, args.sao_total_episodes, args.sao_batch_episodes
        buf_max = args.sao_buffer_max or 2 * B
        sig = torch.as_tensor(sigma, dtype=torch.float32)
        gen = torch.Generator().manual_seed(args.seed * 7919)
        conns = pool.conns
        state, task_of = {}, {}
        lookahead = collections.deque()
        block = [0]
        since_cur = []

        def refill():
            while len(lookahead) < 2 * len(conns) and ctl["started"] + len(lookahead) < total:
                with ctl["cur_lock"]:   # curriculum is shared only with the learner's checkpoint save
                    lookahead.extend(cur.draw(len(conns), 1_000_000 + block[0]))
                block[0] += 1
            while ctl["started"] + len(lookahead) > total:
                lookahead.pop()

        def start(w):
            refill()
            pick = next((p for p in lookahead if p["task_id"] == task_of.get(w)), lookahead[0])   # fewer env rebuilds
            lookahead.remove(pick)
            ctl["started"] += 1
            state[w] = {"plan": pick, "samples": [], "infl_sum": np.zeros(2), "infl_n": 0, "choices": [0, 0, 0]}
            task_of[w] = pick["task_id"]
            conns[w].send(("start", pick))

        def may_start():
            with ctl["cv"]:
                n_buf = len(ctl["buffer"])
            return (ctl["started"] < total and n_buf < buf_max and ctl["eval_req"] is None and not ctl["stop"])

        while not ctl["stop"]:
            for w in range(len(conns)):
                if w not in state and may_start():
                    start(w)
            if not state:
                if ctl["eval_req"] is not None:   # drained: serve the learner's evaluation request
                    jobs = [{"plan": make_plan(args, 1, i, cur.n_tasks), "member": 0} for i in range(args.eval_episodes)]
                    te = time.time()
                    res, _ = run_rollouts(policy, pool, jobs, args, np.zeros(7, np.float32), torch.Generator().manual_seed(0),
                                          record=False)
                    ev = summarize_results(res); ev["seconds"] = round(time.time() - te, 1)
                    task_of.clear()
                    with ctl["cv"]:
                        ctl["eval_res"], ctl["eval_req"] = ev, None
                        ctl["cv"].notify_all()
                    continue
                if ctl["started"] >= total:   # budget spent: tell the learner, keep serving eval requests until stop
                    with ctl["cv"]:
                        ctl["rollout_done"] = True
                        ctl["cv"].notify_all()
                        ctl["cv"].wait(timeout=0.2)
                    continue
                with ctl["cv"]:   # back-pressure: wait for the learner to consume
                    ctl["cv"].wait(timeout=0.2)
                continue
            t0 = time.time()
            ready = wait([conns[w] for w in state], timeout=0.2)
            if not ready:
                continue
            rest = [conns[w] for w in state if conns[w] not in ready]
            more = wait(rest, timeout=args.batch_wait) if rest else []
            ready = set(ready) | set(more)
            ctl["timing"]["env_wait"] += time.time() - t0
            queries = []
            for w in list(state):
                if conns[w] not in ready:
                    continue
                kind, msg = conns[w].recv()
                st = state[w]
                if kind == "done":
                    r = {"plan": st["plan"], "member": 0, "success": msg["success"], "steps": msg["steps"],
                         "stats": msg["stats"], "seconds": msg["seconds"], "consensus_choices": st["choices"],
                         "samples": st["samples"], **({"error": msg["error"], "trace": msg.get("trace")} if "error" in msg else {})}
                    r["reward"], r["effort"], r["ood"] = reward_of(r, args)
                    del state[w]
                    since_cur.append(r)
                    if len(since_cur) >= args.sao_curriculum_every:   # same decay cadence as 64-episode GRPO iterations
                        with ctl["cur_lock"]:
                            cur.update(since_cur)
                        since_cur = []
                    with ctl["cv"]:
                        ctl["buffer"].append(r); ctl["completed"] += 1
                        ctl["cv"].notify_all()
                else:
                    queries.append((w, msg))
            if not queries:
                continue
            t1 = time.time()
            by_lang = collections.defaultdict(list)
            for w, msg in queries:
                by_lang[msg["lang"]].append((w, msg))
            for lang, items in by_lang.items():
                pvs, props = [], []
                for w, msg in items:
                    pk = msg["pkt"]
                    f6, w6 = policy.image_tensor(pk["full_image"]), policy.image_tensor(pk["wrist_image"])
                    pv = policy.pixel_values(f6, w6)
                    if cons_cal is not None:
                        blk = policy.black_tensor()
                        pvs += [pv, policy.pixel_values(blk, w6), policy.pixel_values(f6, blk)]
                        props += [policy.norm_proprio(pk["state"])] * 3
                    else:
                        pvs.append(pv); props.append(policy.norm_proprio(pk["state"]))
                pv_b = torch.stack(pvs); pr_b = np.stack(props)
                outs, vers = [], []
                with torch.inference_mode():
                    for i in range(0, len(pvs), args.infer_batch):
                        with ctl["lock"]:   # the forward is issued atomically w.r.t. optimizer steps (one CUDA stream)
                            vers.append(ctl["version"])
                            outs.append(policy.mean(lang, pv_b[i:i + args.infer_batch], pr_b[i:i + args.infer_batch],
                                                    return_feat=True))
                    mus = torch.cat([o[0] for o in outs]).cpu(); feats = torch.cat([o[1] for o in outs]).cpu()
                row_ver = np.concatenate([[v] * len(o[0]) for v, o in zip(vers, outs)])
                ctl["timing"]["forward_rows"] += len(pvs)
                for j, (w, msg) in enumerate(items):
                    st = state[w]
                    choice = 0
                    if cons_cal is not None:
                        un = policy.unnormalize(mus[3 * j: 3 * j + 3].numpy())
                        infl = np.array([np.abs(un[0, :, :6] - un[1, :, :6]).mean(), np.abs(un[0, :, :6] - un[2, :, :6]).mean()])
                        st["infl_sum"] += infl; st["infl_n"] += 1
                        choice = consensus_choice(cons_cal, st["infl_sum"] / st["infl_n"])
                        st["choices"][choice] += 1
                    k = nv * j + choice
                    mu = mus[k]
                    a = mu + sample_noise(mu.shape, sig, args.dist, gen) if sigma.max() > 0 else mu.clone()
                    n_exec = min(H, args.max_steps - msg["t"])
                    st["samples"].append({"pv": pvs[k], "proprio": props[k], "mu_old": mu.numpy().astype(np.float32),
                                          "a": a.numpy().astype(np.float32), "n_exec": int(n_exec), "lang": lang,
                                          "ver": int(row_ver[k]), "feat": feats[k].numpy().astype(np.float32),
                                          "t": int(msg["t"])})
                    env_actions = [invert_gripper_action(normalize_gripper_action(np.asarray(act, dtype=np.float64), binarize=True))
                                   for act in policy.unnormalize(a.numpy())[:n_exec]]
                    conns[w].send(("chunk", np.stack(env_actions)))
            ctl["timing"]["policy"] += time.time() - t1
    except Exception:
        ctl["error"] = traceback.format_exc()
    finally:
        with ctl["cv"]:
            ctl["rollout_done"] = True
            ctl["cv"].notify_all()


def train_sao(args):
    """Learner side of SAO (main thread). Asynchrony: the rollout thread and the learner share one process, one GPU
    and one copy of the weights; the rollout thread always acts with the latest weights (an optimizer step is visible
    to the next rollout forward, i.e. weights are 'exported' after every step) and never waits for an update, except
    for the bounded-buffer back-pressure. The learner takes the oldest --sao_batch_episodes finished trajectories from
    the FIFO as soon as they are there; trajectories may span several policy versions, which the per-decision
    behaviour means account for. Each update: critic values -> GAE -> one policy step (skipped during
    --value_warmup_updates) -> --value_k critic steps. iter_XXXX directories count UPDATES here."""
    import threading
    import torch
    from libero.libero import benchmark
    import experiments.robot.libero.run_libero_eval as E
    out = Path(args.out)
    if (out / "log.jsonl").exists() and not args.resume_iter_dir:
        raise SystemExit(f"{out} already holds a run (log.jsonl); refusing to overwrite")
    if args.value_lr <= 0:
        args.value_lr = 5.0 * args.lr   # paper ratio (critic lr = 5 x policy lr)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / ("meta.json" if not args.resume_iter_dir else f"meta_resume_{int(time.time())}.json")
    with open(meta_path, "x") as f:
        json.dump({**vars(args), "data_rule": "env.reset() scenes of the suite's TRAINING tasks; perturbations sampled "
                   "here; no LIBERO init-state files, no LIBERO-Plus"}, f, indent=1)
    n_tasks = benchmark.get_benchmark_dict()[args.suite]().n_tasks
    args.max_steps = E.TASK_MAX_STEPS[args.suite]
    sigma = np.full(7, args.sigma, dtype=np.float32); sigma[6] = args.sigma_gripper
    t0 = time.time()
    policy = Policy(args)
    policy.autocast_cache = False   # see Policy.mean: concurrent rollout / learner forwards
    value = ValueHead(args, policy.inner.llm_dim + len(policy.proprio_stats["q01"]) + 1, policy.device)
    print(f"[sao] policy loaded in {time.time() - t0:.1f}s, trainable params {policy.n_trainable / 1e6:.1f}M, "
          f"critic {sum(p.numel() for p in value.net.parameters()) / 1e6:.2f}M (lr {args.value_lr:g}), "
          f"unnorm_key={policy.unnorm_key}", flush=True)
    pool = EnvPool(args.workers, {"suite": args.suite, "feedback_cal": args.feedback_cal, "state_cal": args.state_cal,
                                  "threads": args.threads, "stagger": args.stagger})
    cur_state = None
    if args.resume_iter_dir and (Path(args.resume_iter_dir) / "curriculum.json").exists():
        cur_state = json.loads((Path(args.resume_iter_dir) / "curriculum.json").read_text())
    cur = Curriculum(args, n_tasks, cur_state)
    lock = threading.Lock()
    ctl = {"lock": lock, "cv": threading.Condition(), "cur_lock": threading.Lock(), "buffer": collections.deque(),
           "version": 0, "started": 0, "completed": 0, "stop": False, "rollout_done": False, "error": None,
           "eval_req": None, "eval_res": None, "timing": collections.defaultdict(float)}
    log = open(out / "log.jsonl", "a")
    B = args.sao_batch_episodes

    def request_eval(u, already_set=False):
        with ctl["cv"]:
            if not already_set:
                ctl["eval_req"] = u
            ctl["cv"].notify_all()
            while ctl["eval_req"] is not None and ctl["error"] is None and th.is_alive():
                ctl["cv"].wait(timeout=1.0)
            res, ctl["eval_res"] = ctl["eval_res"], None
        if ctl["error"]:
            raise RuntimeError("rollout thread failed:\n" + ctl["error"])
        print(f"[sao] update {u} eval {json.dumps(res)}", flush=True)
        log.write(json.dumps({"update": u, "version": ctl["version"], "t": round(time.time(), 1), "eval": res}) + "\n"); log.flush()

    def save(u):
        d = out / f"iter_{u:04d}"
        policy.save(d, with_optimizer=args.save_optimizer)
        value.save(d, with_optimizer=args.save_optimizer)
        with ctl["cur_lock"]:
            st = json.dumps(cur.state())
        with open(d / "curriculum.json", "x") as f:
            f.write(st)

    th = threading.Thread(target=sao_rollout_thread, args=(policy, pool, args, sigma, cur, ctl), daemon=True)
    u, last_saved, t_start = args.start_iter, None, time.time()
    try:
        if args.eval_every and args.eval_episodes:
            # the eval of update 0 runs before the rollout thread draws any training plan
            ctl["eval_req"] = u
        th.start()
        if args.eval_every and args.eval_episodes:
            request_eval(u, already_set=True)
        while True:
            tw = time.time()
            with ctl["cv"]:
                while len(ctl["buffer"]) < B and not ctl["rollout_done"] and ctl["error"] is None:
                    ctl["cv"].wait(timeout=1.0)
                if ctl["error"]:
                    raise RuntimeError("rollout thread failed:\n" + ctl["error"])
                if len(ctl["buffer"]) < B:
                    break
                batch = [ctl["buffer"].popleft() for _ in range(B)]
                n_buf, completed = len(ctl["buffer"]), ctl["completed"]
                ctl["cv"].notify_all()
            row = {"update": u, "version": ctl["version"], "t": round(time.time(), 1), "wait_seconds": round(time.time() - tw, 1),
                   "episodes_completed": completed, "buffer_after_pop": n_buf}
            tu = time.time()
            torch.cuda.reset_peak_memory_stats()
            advs, xs, rets, astats = sao_advantages(batch, value, args)
            row["adv"] = astats
            assert astats["adv_finite"], "non-finite advantages"
            if u >= args.value_warmup_updates:
                upd = sao_update(policy, batch, advs, args, sigma, ctl["version"], lock)
                with lock:
                    ctl["version"] += 1
            else:
                vers = [s["ver"] for r in batch for s in r["samples"]]
                upd = {"skipped": "value_warmup", "staleness_mean": float(np.mean([ctl["version"] - v for v in vers])) if vers else None}
            row["update_stats"] = upd
            X = np.concatenate([x for x in xs if x is not None]) if any(x is not None for x in xs) else None
            Y = np.concatenate(rets)
            vb, va = value.steps(X, Y, args.value_k) if X is not None else (float("nan"), float("nan"))
            row["value"] = {"mse_before": round(vb, 5), "mse_after": round(va, 5), "return_var": round(float(np.var(Y)), 5),
                            "return_mean": round(float(Y.mean()), 4) if len(Y) else None, "n": int(len(Y))}
            if args.sao_dump_batches and X is not None:   # small diagnostic dump (critic inputs and targets) for offline checks
                np.savez(out / f"critic_batch_{u:04d}.npz", x=X, y=Y)
            row["learner_seconds"] = round(time.time() - tu, 1)
            row["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            row["train"] = summarize_results(batch)
            row["reward_mean"] = round(float(np.mean([r["reward"] for r in batch])), 4)
            row["rollout_timing"] = {k: round(v, 1) for k, v in ctl["timing"].items()}
            row["elapsed_seconds"] = round(time.time() - t_start, 1)
            errs = [r for r in batch if "error" in r]
            if errs:
                row["first_error"] = errs[0]["error"]; print(errs[0].get("trace", ""), flush=True)
            if args.dump_results:
                with open(out / f"rollouts_{u:04d}.jsonl", "x") as f:
                    for r, A in zip(batch, advs):
                        f.write(json.dumps({k: v for k, v in r.items() if k not in ("samples", "trace")}
                                           | {"adv_first": float(A[0]) if len(A) else None, "n_queries": len(r["samples"])}) + "\n")
            u += 1
            log.write(json.dumps(row) + "\n"); log.flush()
            print(f"[sao] update {u - 1} " + json.dumps({k: row[k] for k in row if k != "t"}), flush=True)
            del batch, advs, xs
            if args.save_every and u % args.save_every == 0:
                save(u); last_saved = u
            if args.eval_every and args.eval_episodes and u % args.eval_every == 0:
                request_eval(u)
        if ctl["error"]:
            raise RuntimeError("rollout thread failed:\n" + ctl["error"])
        if args.save_every and last_saved != u and u > args.start_iter:
            save(u)   # the last update is always saved (the export target is fixed in advance: the last one)
        with ctl["cv"]:
            left = len(ctl["buffer"])
        print(f"[sao] done: {u - args.start_iter} updates, {ctl['completed']} episodes, {left} left in buffer, "
              f"{time.time() - t_start:.0f}s", flush=True)
    finally:
        ctl["stop"] = True
        with ctl["cv"]:
            ctl["cv"].notify_all()
        th.join(timeout=60)
        pool.close()


# ----------------------------------------------------------------------------------------------------------------------
# Export: merged checkpoint in the released-checkpoint layout (for parallel_eval.py)
# ----------------------------------------------------------------------------------------------------------------------
def export(args):
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    out, base, it = Path(args.out), Path(args.base), Path(args.iter_dir)
    assert not out.exists(), f"refusing to overwrite {out}"
    out.mkdir(parents=True)
    vla = AutoModelForVision2Seq.from_pretrained(base, torch_dtype=torch.bfloat16)
    vla = PeftModel.from_pretrained(vla, it / "lora_adapter").merge_and_unload()
    if (it / "action_queries.pt").exists():
        vla.action_queries.weight.data.copy_(torch.load(it / "action_queries.pt", map_location="cpu").to(torch.bfloat16))
    vla.save_pretrained(out)
    for f in base.iterdir():   # processor / tokenizer / modeling files / statistics from the base checkpoint
        if f.is_file() and not f.name.startswith(("model.safetensors", "config.json", "action_head", "proprio_projector")) \
                and ".back." not in f.name and not (out / f.name).exists():
            shutil.copy2(f, out / f.name)
    shutil.copy2(it / "action_head.pt", out / "action_head--checkpoint.pt")
    shutil.copy2(it / "proprio_projector.pt", out / "proprio_projector--checkpoint.pt")
    print(f"exported {out}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export"])
    ap.add_argument("--algo", choices=["grpo", "sao"], default="grpo",
                    help="grpo: group-relative (default); sao: single-rollout asynchronous optimization with a critic")
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--ckpt", default="outputs/LIBERO-Spatial-Pro", help="merged base checkpoint (Pro or C3)")
    ap.add_argument("--resume_iter_dir", default="", help="iteration dir to continue from (LoRA + head + proprio)")
    ap.add_argument("--start_iter", type=int, default=0)
    ap.add_argument("--feedback_cal", default="../evals/calibration/intent_mlp_spatial_ood.json", help="'' = correction off")
    ap.add_argument("--state_cal", default="../evals/calibration/state_libero_spatial.json")
    ap.add_argument("--consensus", default="", help="view-consensus calibration (e.g. C3_train.json); '' = off")
    ap.add_argument("--out")
    # perturbation sampling (training tasks only)
    ap.add_argument("--mix", default="drift:0.4,true:0.4,none:0.2")
    ap.add_argument("--sigma_min", type=float, default=0.0)
    ap.add_argument("--sigma_max", type=float, default=0.4)
    ap.add_argument("--cam_jitter_prob", type=float, default=0.0)
    ap.add_argument("--cam_pos_std", type=float, default=0.02, help="m, per axis")
    ap.add_argument("--cam_rot_std_deg", type=float, default=2.0)
    ap.add_argument("--light_prob", type=float, default=0.0)
    ap.add_argument("--light_scale", type=float, nargs=2, default=[0.6, 1.4])
    ap.add_argument("--light_pos_std", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261014)
    # RL
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--groups", type=int, default=16, help="groups per iteration (distinct task/scene/perturbation)")
    ap.add_argument("--group_size", type=int, default=8, help="K rollouts per group")
    ap.add_argument("--sigma", type=float, default=0.1, help="exploration std, normalized arm-action units")
    ap.add_argument("--sigma_gripper", type=float, default=0.1)
    ap.add_argument("--dist", choices=["gaussian", "laplace"], default="gaussian")
    ap.add_argument("--exec_horizon", type=int, default=8, help="actions executed per chunk (log-prob over these only)")
    ap.add_argument("--effort_coef", type=float, default=0.0)
    ap.add_argument("--ood_coef", type=float, default=0.0)
    ap.add_argument("--adv_norm", choices=["none", "std"], default="none")
    ap.add_argument("--loss_agg", choices=["episode", "token"], default="episode")
    ap.add_argument("--adaptive", type=int, default=1, help="difficulty-targeted plan sampling from training outcomes")
    ap.add_argument("--adaptive_min_accept", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--master_fp32", type=int, default=1, help="keep LoRA / head / proprio / action queries in fp32")
    ap.add_argument("--freeze_head", action="store_true")
    ap.add_argument("--ppo_epochs", type=int, default=1)
    ap.add_argument("--micro_batch", type=int, default=16)
    ap.add_argument("--samples_per_step", type=int, default=128, help="queries per optimizer step")
    ap.add_argument("--max_opt_steps_per_iter", type=int, default=0)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--clip_eps_high", type=float, default=0.28)
    ap.add_argument("--anchor_coef", type=float, default=0.0)
    ap.add_argument("--recompute_old", type=int, default=1, help="recompute mu_old with the learner's micro-batches")
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    # SAO (--algo sao only; --eval_every / --save_every then count updates, iter_XXXX = update count)
    ap.add_argument("--sao_batch_episodes", type=int, default=16, help="finished trajectories per learner update")
    ap.add_argument("--sao_total_episodes", type=int, default=2560, help="training episode budget")
    ap.add_argument("--sao_buffer_max", type=int, default=0, help="back-pressure bound on the FIFO (0 = 2 x batch)")
    ap.add_argument("--sao_eps_low", type=float, default=0.8, help="mask r <= 1 - eps_low")
    ap.add_argument("--sao_eps_high", type=float, default=3.0, help="mask r >= 1 + eps_high")
    ap.add_argument("--sao_alpha", type=float, default=1.5, help="length-adaptive GAE lambda = 1 - 1 / (alpha * l)")
    ap.add_argument("--sao_curriculum_every", type=int, default=64, help="episodes per curriculum decay step")
    ap.add_argument("--sao_dump_batches", action="store_true", help="save critic inputs / targets per update (debug)")
    ap.add_argument("--gamma", type=float, default=0.99, help="discount per chunk decision")
    ap.add_argument("--value_lr", type=float, default=0.0, help="critic lr; 0 = 5 x --lr (paper ratio)")
    ap.add_argument("--value_k", type=int, default=2, help="critic steps per policy update")
    ap.add_argument("--value_hidden", type=int, default=256)
    ap.add_argument("--value_warmup_updates", type=int, default=10, help="initial updates that train only the critic")
    # infrastructure
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--stagger", type=float, default=0.5)
    ap.add_argument("--infer_batch", type=int, default=48)
    ap.add_argument("--batch_wait", type=float, default=0.02, help="s to wait for more workers before a batched query")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_episodes", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--save_optimizer", action="store_true")
    ap.add_argument("--dump_results", action="store_true")
    ap.add_argument("--check_mean", action="store_true")
    # export
    ap.add_argument("--base"); ap.add_argument("--iter_dir")
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    if a.cmd == "train":
        train(a)
    else:
        export(a)
