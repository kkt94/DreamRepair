# When the Camera Fails, Dream What It Should See: World-Model Camera Repair for Vision-Language-Action Policies

Anonymous authors

**Paper:** [`paper/DreamRepair.pdf`](paper/DreamRepair.pdf) (anonymous preprint)

Vision-language-action (VLA) policies act on what their cameras show. Deployed cameras fail without notice: they go black, freeze, lag, repeat, blur, fog up, or have their cables swapped. Such failures cut the success of OpenVLA-OFT, π0.5 and VLA-Adapter on LIBERO by more than half.
- A checkpoint fine-tuned on view perturbations is no more robust on average.
- Holding the last good image is worse than doing nothing, even when the faulty camera is known, because the robot keeps moving while the image does not.

**DreamRepair** repairs the cameras instead of the policy.
1. An action-conditioned video world model draws what each camera should show after the commands the robot just executed.
2. A rule calibrated only on clean runs compares this drawing with the received image.
3. When they agree, the camera is trusted. Otherwise the policy is given the drawing until the camera recovers.

No policy is fine-tuned, and no corrupted image or failure label is used.

Results:
- Across three VLAs, four LIBERO suites and fifteen failures, success under failures roughly doubles, from 32–43% to 75–83%. The cost on clean episodes is 1–3 points.
- With the same world model, always using the drawing, or using an image-only detector, is clearly worse. The gain comes from deciding when to trust the camera.
- DreamRepair also works on a suite absent from world-model training.
- It also works, with a smaller gain, for GR00T N1.6 in SimplerEnv.
- It runs at 1.5–2× the policy's latency.

## Method in the code

DreamRepair sits between the cameras and a frozen VLA policy. At each decision:

1. An action-conditioned world model (Cosmos-Predict2.5 2B, distilled to 4 steps) draws what both views should show after the eight commands just executed. It starts from the views the policy was given at the previous decision.
2. A rule compares each received view with that drawing. Its signals are the overall difference, the difference on pixels the drawing moved, stillness, sharpness and blankness. Their thresholds come from clean runs only and grow with chain depth.
3. A view that agrees goes to the policy unchanged. A view that does not is replaced by the drawing, and the next drawing starts from it until the camera is trusted again.

The policy's weights are never changed.

## Repository layout

| Path | Contents |
|---|---|
| `tools/cam_guard20.py` | **DreamRepair** (rule and evaluation loop) with VLA-Adapter-Pro (`--vla adapter`) or OpenVLA-OFT (`--vla oft`) on LIBERO. Failures (`corrupt`), repairs (`none`, `auto` = DreamRepair, `told`, `stats`) and calibration arms (`cal`, `cal2`) are listed in the module docstring. |
| `tools/cam_guard20p.py` | The same rule with π0.5 (`--vla pi05`, openpi server through `tools/pi_client.py`). |
| `tools/cam_guard20x.py`, `20y.py`, `20hf.py`, `20hf2.py`, `20r.py`, `20r2.py`, `20z.py` | The same rule plus the extra experiments, all off by default. `x`: image-only detector (`simple`), always drawing, noisy execution. `y`: delay of any length. `hf`/`hf2`: failures never used in design, and intermediate severities. `r`/`r2`: return after an outage that ends. `z`: object displacement. |
| `tools/cam_guard20{h,ph,sh,vh}.py` | Hold-last-frame baseline (oracle detection, no world model). |
| `tools/cam_guard20{v,sv}.py` | Per-decision recording for the qualitative figures. |
| `tools/cam_guard20t.py` | Latency percentiles (`--pipeline 1 --timing 1`). |
| `tools/cam_guard20{s,sx}.py`, `tools/simpler_guard_env.py` | SimplerEnv Google Robot with GR00T N1.6. |
| `tools/wm_server.py`, `wm_batch.py`, `wm_fast.py` | World-model server: the policy process sends views and commands over a Unix socket and gets the drawn frames back. |
| `tools/stale_eval.py`, `rii_core.py`, `rii_fast.py` | LIBERO workers (simulation in subprocesses, rendering only at chunk ends). |
| `tools/oft_server.py`, `oft_client.py`, `pi_client.py` | Policy servers and clients for OpenVLA-OFT and π0.5. |
| `tools/chain_collect.py` | Self-rollout data: the world model's own chained drawings, paired with the true frames, for self-rollout training. |
| `tools/summarize_final.py`, `tools/paper_tables.py` | Build every table of the paper from the evaluation logs. |
| `vla_tools/` | Policy wrappers (`rl_vla.Policy` for VLA-Adapter), the openpi launcher and SimplerEnv helpers. |
| `scripts/` | Launchers: calibration, evaluation, SimplerEnv, self-rollout data and world-model training. |
| `env/` | Environment activation scripts for the LIBERO, SimplerEnv and GR00T environments. |
| `third_party/` | Changes to Cosmos-Predict2.5, VLA-Adapter and LIBERO. Each has its base commit (`BASE_COMMIT`), a patch (`changes.patch`) and, for Cosmos, new files (`new_files/`). |

## Setup

Tested on NVIDIA B200 GPUs with CUDA 12.8. There are four Python environments:

| Environment | Used for | Versions |
|---|---|---|
| LIBERO / VLA-Adapter | simulation, VLA-Adapter-Pro, the rule | Python 3.10, torch 2.7.1 |
| Cosmos-Predict2.5 | world-model training and the world-model server | Python 3.10, torch 2.7.0 |
| openpi | π0.5 server | Python 3.11 (JAX) |
| OpenVLA-OFT | OFT server (needs the OFT transformers fork) | as in the OpenVLA-OFT repository |

SimplerEnv uses the GR00T N1.6 environment plus a SimplerEnv environment (`env/activate_simpler.sh`, `env/activate_gr00t16.sh`).

1. Clone the third-party repositories at the commits in `third_party/*/BASE_COMMIT`. Then apply the patches:
   ```bash
   cd cosmos-predict2.5 && git apply $DREAMREPAIR_HOME/third_party/cosmos-predict2.5/changes.patch \
     && cp -r $DREAMREPAIR_HOME/third_party/cosmos-predict2.5/new_files/* .
   cd VLA-Adapter && git apply $DREAMREPAIR_HOME/third_party/VLA-Adapter/changes.patch
   cd LIBERO && git apply $DREAMREPAIR_HOME/third_party/LIBERO/changes.patch
   ```
2. Place Cosmos-Predict2.5 under `$DREAMREPAIR_HOME/third_party/cosmos-predict2.5`, with its own `.venv`. Place VLA-Adapter, LIBERO, openpi and SimplerEnv under `$VLA_HOME`. Set the two variables:
   ```bash
   export DREAMREPAIR_HOME=/path/to/this/repository
   export VLA_HOME=/path/to/policies   # VLA-Adapter/, LIBERO/, openpi/, simpler/, hf_cache/, .venv
   ```
3. Policies are used as released:
   - VLA-Adapter-Pro LIBERO checkpoints go in `VLA-Adapter/outputs/LIBERO-{Spatial,Object,Goal,Long}-Pro`.
   - OpenVLA-OFT uses `moojink/openvla-7b-oft-finetuned-libero-*`.
   - π0.5 uses openpi's `pi05_libero`.
   - SimplerEnv uses `nvidia/GR00T-N1.6-fractal`.

Logs, threshold tables and world-model checkpoints are written under `$DREAMREPAIR_HOME/log/`.

## World model

The world model is Cosmos-Predict2.5 2B (action-conditioned). It is fine-tuned on LIBERO two-view clips (third-person and wrist concatenated to 256×512, 9 frames = 8 commands) and distilled with DMD2 to 4 steps. Self-rollout training then continues both models on the world model's own chained drawings:

- Data: `scripts/chain_collect2.sh` runs `tools/chain_collect.py`.
- Training: the teacher is trained with experiment `ac_libero_cmd2v_2b_256`, then the student with `dmd2_libero_cmd2v_2b_256`.
- `scripts/ctl_selfroll.sh` shows the full two-stage recipe. It runs the clean-data control of equal budget.
- `scripts/wm_fractal_chain.sh` does the same for SimplerEnv.

The checkpoints are about 4.3 GB each and will be released separately.

## Calibration and evaluation

Thresholds come from clean episodes only (episodes 20–24 of each task). They are disjoint from the evaluation episodes (0–9):

```bash
# thresholds for one suite, policy and world model -> log/stale/auto_cal_<name>_table{,2}.json
bash scripts/calib_wm.sh <gpu> libero_spatial LIBERO-Spatial-Pro spatial <world_model.pt> [--vla oft]

# DreamRepair under failures; arms are <failure>:<repair>
X="--sharp 0.6,0.3 --act -1 --pfrac 0"
WM=<world_model.pt> bash scripts/rule_run.sh <gpu> libero_spatial LIBERO-Spatial-Pro spatial \
  clean:none,clean:auto,black:auto,freeze2:auto,delay3:auto,fog:auto 0-9 my_run $X --vla oft --seed 0
```

- Failures: `clean`, `black`, `black1`, `noise`, `freeze`, `freeze2`, `delay3`, `replay`, `blur`, `fog`, `glare`, `lens`, `shift`, `swap`, `flicker`, `transient`.
- Repairs: `none` (policy alone), `auto` (DreamRepair) and `told` (oracle detection).
- π0.5: set `RULE_TOOL=cam_guard20p` and pass `--vla pi05`.
- Hold-last-frame baseline: set `RULE_TOOL=cam_guard20h` (or `20ph`).
- SimplerEnv: run `scripts/simpler_calib.sh`, then `scripts/simpler_run.sh` (`WM`, `WM_EXP`, `TASKS`).
- Latency: set `RULE_TOOL=cam_guard20t` and pass `--pipeline 1 --timing 1`.

`tools/summarize_final.py` and `tools/paper_tables.py` read the logs in `log/stale/` and write the tables.

## License

The code in this repository is released for research use. The third-party patches follow the licenses of their repositories: Cosmos-Predict2.5 (Apache-2.0), VLA-Adapter (MIT) and LIBERO (MIT).
