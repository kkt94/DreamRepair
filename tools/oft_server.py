"""OpenVLA-OFT policy server. OFT needs moojink's transformers fork (vla/env_oft) and cannot share a process with
VLA-Adapter (vla/.venv), so it runs here and the harness talks to it over a Unix socket (multiprocessing.connection,
pickled numpy), as tools/wm_server.py. Started by tools/oft_client.py (OFTPolicy); can also be run by hand:
  cd vla/openvla-oft; PYTHONPATH=../LIBERO:. ../env_oft/bin/python ../../vla_rl/tools/oft_server.py <sock> <libero suite> [max_batch]
Model and settings are those of the official LIBERO eval (openvla-oft run_libero_eval, as vla/tools/parallel_eval.py
--codebase oft): moojink/openvla-7b-oft-finetuned-<suite> from the local hf_cache snapshot, 2 images (third-person,
wrist), proprio, L1 regression head, center crop, 8-step chunks, unnorm key libero_<suite>_no_noops.
Requests -> replies:
  ("info",) -> dict(ckpt, unnorm_key, K=8, A=7, proprio_stats, action_stats)
  ("act", third uint8 [B,H,W,3], wrist uint8 [B,H,W,3], proprio float [B,8] NORMALIZED, lang str)
      -> float32 [B,8,7]: the L1 head's normalized action chunk (before unnormalization). Images are the
      harness frames (already 180-degree rotated as get_libero_image does); any H,W: prepare_images_for_vla
      resizes to 224 when needed (resize_image_for_policy), then center crop 0.9 and the processor, per image,
      exactly as get_vla_action. Batched version of OpenVLAForActionPrediction.predict_action (which is batch 1 only).
  ("norm_proprio", raw float [B,8] or [8]) -> float64, normalize_proprio(raw, norm_stats[unnorm_key]["proprio"])
      raw = eef pos(3), quat2axisangle(eef quat)(3), gripper qpos(2), as prepare_observation's "state".
  ("unnorm", x [8,7] or [B,8,7]) -> float64, vla._unnormalize_actions(x, unnorm_key): the actions run_libero_eval
      takes from get_action, before process_action (normalize_gripper_action(binarize) + invert_gripper_action).
  ("ref", third uint8 [H,W,3], wrist uint8 [H,W,3], raw proprio [8], lang) -> float64 [8,7]: the official
      get_vla_action on one observation (unnormalized), for checking "act" + "unnorm" against the reference.
  ("act_full", same as "act") -> the same through the official full LM call (hidden_states[-1], logits, KV cache);
      "act" runs the decoder alone (last_hidden_state = the same normed tensor), bit-identical, ~8 GB less at batch 16.
  ("stats",) -> seconds spent in image preprocessing / model, peak and reserved GPU memory.
  ("close",) -> stops the server.
Batch B > 1 is not bit-identical to batch 1 (bf16 GEMM tiling): max 1.2e-2, mean 1.2e-3 on the normalized chunk."""
import os, sys, time, traceback
from multiprocessing.connection import Listener
import numpy as np

sock, suite = sys.argv[1], sys.argv[2]   # the suite name puts "libero" on argv: prismatic.vla.constants -> LIBERO
max_batch = int(sys.argv[3]) if len(sys.argv) > 3 else 16
assert suite.startswith("libero_"), suite
V = __import__("os").environ["VLA_HOME"]
REPO = {"libero_spatial": "moojink/openvla-7b-oft-finetuned-libero-spatial", "libero_object": "moojink/openvla-7b-oft-finetuned-libero-object",
        "libero_goal": "moojink/openvla-7b-oft-finetuned-libero-goal", "libero_10": "moojink/openvla-7b-oft-finetuned-libero-10"}
ckpt = os.environ.get("OFT_CKPT") or REPO[suite]
if not os.path.isdir(ckpt):
    from huggingface_hub import snapshot_download
    ckpt = snapshot_download(ckpt, local_files_only=True)   # local hf_cache snapshot only, never a download
import torch
import experiments.robot.libero.run_libero_eval as E
import experiments.robot.openvla_utils as U
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM, IGNORE_INDEX, ACTION_PROPRIO_NORMALIZATION_TYPE
assert (ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM) == (7, 8, 8), (ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM)
# local snapshot = the shared HF cache: do not rewrite its config.json / copy modeling files (as parallel_eval oft_config)
U.update_auto_map = lambda *a, **k: None
U.check_model_logic_mismatch = lambda *a, **k: None
cfg = E.GenerateConfig(model_family="openvla", pretrained_checkpoint=ckpt, use_l1_regression=True, use_diffusion=False, use_film=False,
                       num_images_in_input=2, use_proprio=True, center_crop=True, num_open_loop_steps=8, lora_rank=32, unnorm_key="",
                       task_suite_name=suite)
E.validate_config(cfg)
t0 = time.time()
vla, head, proj, _, processor = E.initialize_model(cfg)   # fills cfg.unnorm_key (check_unnorm_key)
DEV = U.DEVICE
print(f"[oft_server] {ckpt} unnorm_key={cfg.unnorm_key} norm={ACTION_PROPRIO_NORMALIZATION_TYPE} loaded in {time.time() - t0:.0f} s, "
      f"{torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
prompts = {}; TM = {"pre": 0.0, "model": 0.0}
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(int(os.environ.get("OFT_PRE_THREADS", "8")))


def prompt_ids(lang, im):
    if lang not in prompts:
        p = f"In: What action should the robot take to {lang.lower()}?\nOut:"
        x = processor(p, im)
        prompts[lang] = (p, x["input_ids"], x["attention_mask"])
    return prompts[lang]


def pixel_values(third, wrist, lang):
    """[B, 12, 224, 224] bf16: per sample torch.cat([processor(prompt, third), processor(prompt, wrist)], dim=1)"""
    def one(im):
        im = U.prepare_images_for_vla([np.ascontiguousarray(im)], cfg)[0]
        return im, processor.image_processor(im, return_tensors="pt")["pixel_values"]
    if lang not in prompts: prompt_ids(lang, U.prepare_images_for_vla([np.ascontiguousarray(third[0])], cfg)[0])
    px = list(POOL.map(one, [x for ab in zip(third, wrist) for x in ab]))   # per image, independent: threads only reorder work
    return torch.cat([torch.cat([px[2 * i][1], px[2 * i + 1][1]], dim=1) for i in range(len(third))], 0).to(DEV, dtype=torch.bfloat16)


@torch.inference_mode()
def act(third, wrist, proprio, lang, full=False):
    """OpenVLAForActionPrediction.predict_action + _regression_or_discrete_prediction (L1 head), batch B, one prompt"""
    t0 = time.time(); m = vla; B = len(third); pv = pixel_values(third, wrist, lang); _, ids, am = prompts[lang]; t1 = time.time(); TM["pre"] += t1 - t0
    ids = ids.to(DEV); am = am.to(DEV)
    if not torch.all(ids[:, -1] == 29871):
        ids = torch.cat((ids, torch.unsqueeze(torch.Tensor([29871]).long(), dim=0).to(DEV)), dim=1)
    ids = ids.expand(B, -1).contiguous(); am = am.expand(B, -1).contiguous()
    labels = ids.clone(); labels[:] = IGNORE_INDEX
    NPT = ids.shape[-1] - 1
    ids, am = m._prepare_input_for_action_prediction(ids, am)
    labels = m._prepare_labels_for_action_prediction(labels, ids)
    emb = m.get_input_embeddings()(ids)
    mask = m._process_action_masks(labels)
    lang_emb = emb[~mask].reshape(B, -1, emb.shape[2])
    patches = m._process_vision_features(pv, lang_emb, False)
    pr = torch.Tensor(np.asarray(proprio)).to(patches.device, dtype=patches.dtype)
    patches = m._process_proprio_features(patches, pr, proj)
    NP = m.vision_backbone.get_num_patches() * m.vision_backbone.get_num_images_in_input() + 1
    emb = emb * ~mask.unsqueeze(-1)
    mm, mma = m._build_multimodal_attention(emb, patches, am)
    if full:   # as the official code: all hidden states, logits and a KV cache are built and thrown away
        out = m.language_model(input_ids=None, attention_mask=mma, position_ids=None, past_key_values=None, inputs_embeds=mm, labels=None,
                               use_cache=None, output_attentions=False, output_hidden_states=True, return_dict=True)
        hl = out.hidden_states[-1]
    else:      # the same last (normed) hidden state from the decoder alone: no logits, no cache, no stored layers
        hl = m.language_model.model(input_ids=None, attention_mask=mma, position_ids=None, past_key_values=None, inputs_embeds=mm,
                                    use_cache=False, output_attentions=False, output_hidden_states=False, return_dict=True).last_hidden_state
    h = hl[:, NP + NPT: NP + NPT + ACTION_DIM * NUM_ACTIONS_CHUNK, :]
    a = head.predict_action(h).reshape(B, NUM_ACTIONS_CHUNK, ACTION_DIM).float().cpu().numpy(); TM["model"] += time.time() - t1
    return a


def ref(third, wrist, raw, lang):
    obs = {"full_image": np.ascontiguousarray(third), "wrist_image": np.ascontiguousarray(wrist), "state": np.asarray(raw, np.float64)}
    a = U.get_vla_action(cfg, vla, processor, obs, lang, action_head=head, proprio_projector=proj, use_film=False)
    return np.stack(a)


if os.path.exists(sock): os.remove(sock)
print(f"[oft_server] ready on {sock}: {suite}, max batch {max_batch}", flush=True)
with Listener(sock, family="AF_UNIX") as lst:
    while True:
        conn = lst.accept(); n, busy = 0, 0.0
        try:
            while True:
                msg = conn.recv()
                if msg[0] == "info":
                    st = vla.norm_stats[cfg.unnorm_key]
                    conn.send(dict(ckpt=ckpt, unnorm_key=cfg.unnorm_key, K=NUM_ACTIONS_CHUNK, A=ACTION_DIM, proprio_stats=st["proprio"],
                                   action_stats=st["action"], norm=str(ACTION_PROPRIO_NORMALIZATION_TYPE)))
                elif msg[0] == "act":
                    _, third, wrist, proprio, lang = msg; t = time.time(); assert len(third) == len(wrist) == len(proprio)
                    conn.send(np.concatenate([act(third[i:i + max_batch], wrist[i:i + max_batch], proprio[i:i + max_batch], lang)
                                              for i in range(0, len(third), max_batch)]))
                    n += len(third); busy += time.time() - t
                elif msg[0] == "act_full":   # official forward (hidden_states[-1] of the full LM call), for checking "act"
                    _, third, wrist, proprio, lang = msg; conn.send(act(third, wrist, proprio, lang, full=True)); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                elif msg[0] == "stats":
                    conn.send(dict(TM, peak_gb=torch.cuda.max_memory_allocated() / 2**30, reserved_gb=torch.cuda.memory_reserved() / 2**30))
                elif msg[0] == "norm_proprio":
                    conn.send(U.normalize_proprio(np.asarray(msg[1], np.float64), vla.norm_stats[cfg.unnorm_key]["proprio"]))
                elif msg[0] == "unnorm":
                    conn.send(vla._unnormalize_actions(np.asarray(msg[1]), cfg.unnorm_key))
                elif msg[0] == "ref":
                    conn.send(ref(*msg[1:]))
                elif msg[0] == "close":
                    conn.close(); print(f"[oft_server] closed after {n} queries, {busy:.0f} s busy, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True); sys.exit(0)
        except EOFError:
            print(f"[oft_server] client left after {n} queries, {busy:.0f} s busy", flush=True); sys.exit(0)  # do not outlive the client
        except Exception:
            traceback.print_exc()
            try: conn.send(("error", traceback.format_exc()))
            except Exception: pass
            sys.exit(1)
