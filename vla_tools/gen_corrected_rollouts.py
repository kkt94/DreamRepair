"""
Correction-distillation data: rollouts of VLA-Adapter-Pro + the runtime correction (intent-tracking feedback v2 +
state correction) on the LIBERO TRAINING tasks of a suite, under robot-side perturbations sampled here.

No evaluation data is touched:
  * scenes come from the environment's own reset sampling (env.seed(episode_seed); env.reset() object placement);
    LIBERO's init-state files (suite.get_task_init_states) and LIBERO-Plus tasks are never loaded;
  * robot perturbations are drawn by this script (per-episode RNG from --seed and the episode index).

Perturbation types (one per episode, mixed by --mix, default drift:0.4,true:0.4,none:0.2):
  drift  only the controller's posture target is perturbed: the robot's initial_qpos = nominal + N(0, sigma^2) per joint
         before env.reset() (set in env.robot_configs: LIBERO's hard reset re-creates the Robot objects from these
         configs), so the controller is (re)loaded with that posture as its nullspace target; the joints are then put
         back at the nominal configuration (+ N(0, 0.02^2) jitter, all kinds) and that state is loaded with
         env.set_init_state. Same mechanism as the LIBERO-Plus robot-initial-state variants (arm drifts in the first
         ~20 steps).
  true   as drift, and after set_init_state the joints are placed at robot.init_qpos (= tools/dynamics.py
         true_robot_init): the arm really starts at the perturbed configuration.
  none   nominal robot.
sigma ~ U(--sigma_min, --sigma_max) per episode (rad), perturbed joints clipped to the joint ranges minus a 0.05 rad margin.

Wrapper order and the episode loop are those of tools/parallel_eval.py / the official run_episode (10 idle steps with
the dummy action, then the policy with 8-step open-loop chunks, max 220 steps for libero_spatial):
  innermost  recorder (sees the action really sent to the simulator)
             true-pose hook on set_init_state
             intent-tracking feedback v2 (intent_mlp.py) on step/reset/set_init_state
  outermost  state correction (state_correction.py, acts only during the idle steps)
Recorded per policy step (exactly the RLDS training-data layout: the observation BEFORE the action):
  image / wrist_image  env images rotated 180 deg ([::-1, ::-1]), 256x256 uint8, as get_libero_image does and as the
                       existing *_no_noops RLDS stores them (checked against libero_spatial_no_noops)
  state (8)            eef pos (3), axis-angle (3), gripper qpos (2)
  joint_state (7)
  action (7)           EXECUTED action (after correction; gripper -1 open / +1 close, as executed)
  raw_action (7)       the policy's action after the official process_action, before any correction
  corr_gain / corr_rate  per-step flags: v2 gain / rate compensation fired on this step
Episodes: <out>/episodes/ep{index:06d}.npz (compressed) for successes (failures only with --save_failures, in
<out>/failures/); every episode (success or not) is one line of <out>/episodes.jsonl with its perturbation and
correction statistics. Idle steps are not recorded (they are not in the RLDS data either).

Run inside `source vla/activate.sh libero` (cwd VLA-Adapter):
    python ../tools/gen_corrected_rollouts.py --suite libero_spatial --ckpt outputs/LIBERO-Spatial-Pro \
        --feedback_cal ../evals/calibration/intent_mlp_spatial.json \
        --state_cal ../evals/calibration/state_libero_spatial.json \
        --n_episodes 3000 --workers 8 --threads 2 --out ../data/distill/spatial_v2
    python ../tools/gen_corrected_rollouts.py --summarize ../data/distill/spatial_v2
Rerunning the same command resumes (finished episode indices are skipped).
"""

import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))


def parse_mix(spec):
    mix = {}
    for item in spec.split(","):
        k, v = item.split(":")
        assert k in ("drift", "true", "none"), f"unknown perturbation type {k}"
        mix[k] = float(v)
    s = sum(mix.values())
    return {k: v / s for k, v in mix.items()}


def episode_plan(args, index, n_tasks):
    """Task, perturbation type, sigma and the raw joint noise of episode `index` (deterministic in --seed, index)."""
    import numpy as np
    rng = np.random.default_rng([args.seed, index])
    mix = parse_mix(args.mix)
    kinds = sorted(mix)
    kind = kinds[rng.choice(len(kinds), p=[mix[k] for k in kinds])]
    sigma = float(rng.uniform(args.sigma_min, args.sigma_max)) if kind != "none" else 0.0
    return {
        "index": index,
        "task_id": index % n_tasks,
        "kind": kind,
        "sigma": sigma,
        "z": rng.standard_normal(7),            # joint noise = sigma * z
        "nominal_noise": rng.normal(0.0, 0.02, 7),  # start-joint jitter around nominal (all kinds)
        "env_seed": int((args.seed * 1_000_003 + index) % (2 ** 31 - 1)),
    }


def load_done(path):
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            done.add(json.loads(line)["index"])
    return done


def run_worker(args):
    import numpy as np
    from libero.libero import benchmark

    import experiments.robot.libero.run_libero_eval as E
    from experiments.robot.libero.libero_utils import get_libero_wrist_image
    from experiments.robot.robot_utils import set_seed_everywhere

    out = Path(args.out)
    done = load_done(out / "episodes.jsonl")
    suite = benchmark.get_benchmark_dict()[args.suite]()
    n_tasks = suite.n_tasks
    todo = [i for i in range(args.n_episodes) if i % args.workers == args.worker_id and i not in done]
    if not todo:
        return
    plans = [episode_plan(args, i, n_tasks) for i in todo]

    cfg = E.GenerateConfig(pretrained_checkpoint=args.ckpt, task_suite_name=args.suite, use_pro_version=True,
                           num_images_in_input=2, use_proprio=True, seed=args.policy_seed)
    E.validate_config(cfg)
    set_seed_everywhere(cfg.seed)
    model, action_head, proprio_projector, noisy_action_projector, processor = E.initialize_model(cfg)
    resize_size = E.get_image_resize_size(cfg)
    max_steps = E.TASK_MAX_STEPS[cfg.task_suite_name]

    fbc = json.loads(Path(args.feedback_cal).read_text())["feedback"]
    assert fbc.get("mode") == "intent_mlp", "this generator distills the v2 correction (mode intent_mlp)"
    state_cal = json.loads(Path(args.state_cal).read_text())["state"] if args.state_cal else None

    (out / "episodes").mkdir(exist_ok=True)
    if args.save_failures:
        (out / "failures").mkdir(exist_ok=True)
    log = open(out / "episodes.jsonl", "a")

    by_task = collections.defaultdict(list)
    for p in plans:
        by_task[p["task_id"]].append(p)
    for task_id, task_plans in sorted(by_task.items()):
        task = suite.get_task(task_id)
        env, lang = E.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
        env, hooks = wrap_env(env, fbc, state_cal)
        assert env.env.robot_configs[0].get("initial_qpos") is None, "expected the robot model's default posture"
        robot = env.env.robots[0]
        nominal = np.array(robot.init_qpos, dtype=np.float64)   # robot model default (LIBERO nominal start posture)
        jr = np.array(env.env.sim.model.jnt_range[robot._ref_joint_indexes])
        lo, hi = jr[:, 0] + 0.05, jr[:, 1] - 0.05
        for p in task_plans:
            t0 = time.time()
            q_target = np.clip(nominal + p["sigma"] * p["z"], lo, hi) if p["kind"] != "none" else nominal.copy()
            rec = {"images": [], "wrist": [], "state": [], "joints": [], "raw": [], "exec": [], "gain": [], "rate": []}
            success, err = False, None
            try:
                obs = start_episode(env, hooks, p, q_target, nominal)
                q_start = np.array(obs["robot0_joint_pos"], dtype=np.float64)
                wait_changed = 0
                for _ in range(cfg.num_steps_wait):
                    dummy = np.asarray(E.get_libero_dummy_action(cfg.model_family), dtype=np.float64)
                    obs, reward, done, info = env.step(dummy.tolist())
                    wait_changed += int(np.abs(hooks["last_exec"] - dummy).max() > 1e-6)
                q_policy0 = np.array(obs["robot0_joint_pos"], dtype=np.float64)
                queue = collections.deque(maxlen=cfg.num_open_loop_steps)
                for t in range(max_steps):
                    observation, img = E.prepare_observation(obs, resize_size)
                    rec["images"].append(np.ascontiguousarray(img))
                    rec["wrist"].append(np.ascontiguousarray(get_libero_wrist_image(obs)))
                    rec["state"].append(np.array(observation["state"], dtype=np.float32))  # before get_action normalizes it
                    rec["joints"].append(np.array(obs["robot0_joint_pos"], dtype=np.float32))
                    if len(queue) == 0:
                        queue.extend(E.get_action(cfg, model, observation, lang, processor=processor,
                                                  action_head=action_head, proprio_projector=proprio_projector,
                                                  noisy_action_projector=noisy_action_projector,
                                                  use_film=cfg.use_film, use_minivlm=cfg.use_minivlm))
                    action = E.process_action(queue.popleft(), cfg.model_family)
                    fired0 = dict(hooks["intent"].fired)
                    obs, reward, done, info = env.step(action.tolist())
                    rec["raw"].append(np.asarray(action, dtype=np.float32))
                    rec["exec"].append(hooks["last_exec"].astype(np.float32))
                    rec["gain"].append(hooks["intent"].fired["gain"] > fired0["gain"])
                    rec["rate"].append(hooks["intent"].fired["rate"] > fired0["rate"])
                    if done:
                        success = True
                        break
            except Exception as exc:  # the official run_episode also counts an exception as a failure
                err = repr(exc)
            n = len(rec["exec"])
            raw = np.asarray(rec["raw"]).reshape(-1, 7); exe = np.asarray(rec["exec"]).reshape(-1, 7)
            diff = np.abs(exe - raw)[:, :6] if n else np.zeros((0, 6))
            saved = None
            if n and (success or args.save_failures):
                saved = save_episode(out / ("episodes" if success else "failures") / f"ep{p['index']:06d}.npz", rec, p,
                                     task, lang, success, q_target, q_start, q_policy0)
            row = {
                "index": p["index"], "task_id": task_id, "task_name": task.name, "language": lang,
                "success": bool(success), "steps": n, "seconds": round(time.time() - t0, 2),
                "kind": p["kind"], "sigma": round(p["sigma"], 4), "env_seed": p["env_seed"],
                "q_target_minus_nominal": np.round(q_target - nominal, 4).tolist(),
                "start_joint_dev": round(float(np.abs(q_start - nominal).max()), 4) if err is None or n else None,
                "corr_changed_steps": int((diff.max(1) > 1e-6).sum()) if n else 0,
                "corr_mean_abs_T": round(float(diff[:, :3].mean()), 5) if n else 0.0,
                "corr_mean_abs_R": round(float(diff[:, 3:].mean()), 5) if n else 0.0,
                "corr_gain_steps": int(np.sum(rec["gain"])), "corr_rate_steps": int(np.sum(rec["rate"])),
                "state_corrected_steps": hooks["state"]["moved"] if hooks["state"] is not None else 0,
                "wait_steps_changed": wait_changed if err is None or n else None,
                "saved": str(saved.relative_to(out)) if saved else None,
                **({"error": err} if err else {}),
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
        env.close()
        del env


def wrap_env(env, fbc, state_cal):
    """Recorder -> true-pose hook -> intent v2 -> state correction, as in parallel_eval.py (--true_robot_init via
    tools/dynamics.py, --feedback_cal intent_mlp, --state_cal). The true-pose flag is set per episode."""
    import numpy as np
    from robosuite.utils.transform_utils import quat2mat
    from scipy.spatial.transform import Rotation as Rot
    from intent_mlp import IntentFeedbackMLP
    hooks = {"last_exec": None, "true_pose": False, "state": None}

    # innermost: the action that reaches the simulator (after every correction)
    sim_step = env.step

    def recorded_step(action, _step=sim_step):
        hooks["last_exec"] = np.array(action, dtype=np.float64)
        return _step(action)
    env.step = recorded_step

    # true-pose hook: identical to tools/dynamics.py perturb_env(..., true_robot_init=True), switchable per episode
    inner = env.env
    raw_set_init = env.set_init_state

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

    # intent-tracking feedback v2 (same code as parallel_eval.py, mode intent_mlp)
    intent = IntentFeedbackMLP(fbc, fbc["model"])
    hooks["intent"] = intent
    in_step, in_reset, in_set_init = env.step, env.reset, env.set_init_state
    read = lambda o: (Rot.from_matrix(quat2mat(o["robot0_eef_quat"])), o["robot0_eef_pos"], o["robot0_gripper_qpos"],
                      o["robot0_joint_pos"])

    def intent_step(action, _step=in_step):
        a = intent.correct(action)
        obs_, *rest = _step(a.tolist())
        intent.update(*read(obs_))
        return (obs_, *rest)

    def intent_reset(*a, _reset=in_reset, **k):
        intent.reset()
        return _reset(*a, **k)

    def intent_set_init(*a, _set=in_set_init, **k):
        obs_ = _set(*a, **k)
        intent.reset(); intent.update(*read(obs_))
        return obs_
    env.step, env.reset, env.set_init_state = intent_step, intent_reset, intent_set_init

    # outermost: state correction during the idle steps
    if state_cal is not None:
        import state_correction
        env, hooks["state"] = state_correction.wrap(env, state_cal)
    return env, hooks


def start_episode(env, hooks, p, q_target, nominal):
    """Scene from env.reset() (seeded per episode); controller posture target = q_target; joints nominal (drift/none) or
    at q_target (true). The start state goes through env.set_init_state so every wrapper initializes as in evaluation."""
    import numpy as np
    # hard reset re-creates the Robot from robot_configs: its init_qpos (and the controller's nullspace target, set when
    # the controller is loaded in robot.reset) become q_target; "none" keeps the robot model's default
    env.env.robot_configs[0]["initial_qpos"] = None if p["kind"] == "none" else np.array(q_target)
    hooks["true_pose"] = p["kind"] == "true"
    env.seed(p["env_seed"])             # LIBERO: np.random.seed -> object placement and robot reset noise
    env.reset()
    sim, robot = env.env.sim, env.env.robots[0]
    assert np.allclose(robot.init_qpos, q_target), "posture target was not applied"
    # joints at the nominal configuration + N(0, 0.02^2): LIBERO's reset itself adds no joint noise, while the training
    # demos start within ~0.02 rad of nominal (state_libero_spatial.json q_thresh 0.08 = 99th pct of the max deviation)
    sim.data.qpos[robot._ref_joint_pos_indexes] = nominal + p["nominal_noise"]
    sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
    sim.forward()
    return env.set_init_state(env.get_sim_state())


def save_episode(path, rec, p, task, lang, success, q_target, q_start, q_policy0):
    import numpy as np
    tmp = path.with_name(path.name + ".tmp")
    assert not path.exists(), f"refusing to overwrite {path}"
    with open(tmp, "xb") as f:
        np.savez_compressed(
            f,
            image=np.stack(rec["images"]).astype(np.uint8), wrist_image=np.stack(rec["wrist"]).astype(np.uint8),
            state=np.stack(rec["state"]), joint_state=np.stack(rec["joints"]),
            action=np.stack(rec["exec"]), raw_action=np.stack(rec["raw"]),
            corr_gain=np.asarray(rec["gain"], dtype=bool), corr_rate=np.asarray(rec["rate"], dtype=bool),
            language=np.array(lang), task_name=np.array(task.name), task_id=np.int32(p["task_id"]),
            index=np.int64(p["index"]), success=np.bool_(success), kind=np.array(p["kind"]), sigma=np.float64(p["sigma"]),
            env_seed=np.int64(p["env_seed"]), q_target=q_target, q_start=q_start, q_policy0=q_policy0,
        )
    os.link(tmp, path)   # fails if the target exists (no overwrite)
    os.unlink(tmp)
    return path


def summarize(out):
    out = Path(out)
    rows, seen = [], set()
    for line in (out / "episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["index"] not in seen:
            seen.add(r["index"]); rows.append(r)
    lines = [f"{out.name}: {sum(r['success'] for r in rows)}/{len(rows)} successful episodes"]
    for kind in ("drift", "true", "none"):
        v = [r for r in rows if r["kind"] == kind]
        if not v:
            continue
        pol = sum(r["steps"] for r in v)
        lines.append(f"  {kind:5s} n={len(v):5d} success {100 * sum(r['success'] for r in v) / len(v):5.1f}%  "
                     f"steps changed by correction {100 * sum(r['corr_changed_steps'] for r in v) / max(pol, 1):5.1f}% "
                     f"(gain {100 * sum(r['corr_gain_steps'] for r in v) / max(pol, 1):.1f}%, "
                     f"rate {100 * sum(r['corr_rate_steps'] for r in v) / max(pol, 1):.1f}%)  "
                     f"episodes with any change {100 * sum(r['corr_changed_steps'] > 0 for r in v) / len(v):5.1f}%  "
                     f"state-corrected {100 * sum(r['state_corrected_steps'] > 0 for r in v) / len(v):5.1f}%")
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r["success"])
    lines.append("  per task: " + " ".join(f"{t}:{sum(v)}/{len(v)}" for t, v in sorted(by_task.items())))
    secs = [r["seconds"] for r in rows]
    lines.append(f"  mean episode wall time {sum(secs) / max(len(secs), 1):.1f}s, errors {sum('error' in r for r in rows)}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


def launch(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"ckpt": args.ckpt, "suite": args.suite, "n_episodes": args.n_episodes, "seed": args.seed,
            "policy_seed": args.policy_seed, "mix": args.mix, "sigma_min": args.sigma_min, "sigma_max": args.sigma_max,
            "feedback_cal": os.path.abspath(args.feedback_cal), "state_cal": os.path.abspath(args.state_cal) if args.state_cal else "",
            "scene_source": "env.reset() object placement, seeded per episode (no init-state files, no LIBERO-Plus)"}
    meta_path = out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        diff = {k: (old.get(k), v) for k, v in meta.items() if k != "n_episodes" and old.get(k) != v}
        assert not diff, f"{out} holds a different generation: {diff}"
        meta["n_episodes"] = max(meta["n_episodes"], old.get("n_episodes", 0))
    meta_path.write_text(json.dumps(meta, indent=1))
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    procs = []
    for w in range(args.workers):
        cmd = [sys.executable, __file__, "--worker_id", str(w)] + sys.argv[1:]
        wlog = open(out / f"worker{w}.log", "a")
        procs.append(subprocess.Popen(cmd, env=env, stdout=wlog, stderr=subprocess.STDOUT))
        time.sleep(args.stagger)
    t0 = time.time()
    codes = [p.wait() for p in procs]
    print(f"workers finished in {(time.time() - t0) / 60:.1f} min, exit codes {codes}")
    summarize(out)
    if any(codes):
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/LIBERO-Spatial-Pro")
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--feedback_cal", default="../evals/calibration/intent_mlp_spatial.json")
    ap.add_argument("--state_cal", default="../evals/calibration/state_libero_spatial.json")
    ap.add_argument("--n_episodes", type=int, default=3000, help="episodes in total (task = index %% n_tasks)")
    ap.add_argument("--mix", default="drift:0.4,true:0.4,none:0.2")
    ap.add_argument("--sigma_min", type=float, default=0.0)
    ap.add_argument("--sigma_max", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=20261013, help="scene + perturbation seed (per-episode RNG)")
    ap.add_argument("--policy_seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stagger", type=float, default=6.0)
    ap.add_argument("--save_failures", action="store_true", help="also keep the arrays of failed episodes (failures/)")
    ap.add_argument("--out")
    ap.add_argument("--worker_id", type=int, default=-1)
    ap.add_argument("--summarize")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
    elif args.worker_id >= 0:
        run_worker(args)
    else:
        launch(args)
