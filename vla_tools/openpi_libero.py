"""
openpi (Physical Intelligence pi0 / pi0.5) policies inside tools/parallel_eval.py (`--codebase openpi`).

The evaluator, the simulator and every plug-in wrapper run in the main venv (activate_openpi.sh = activate.sh + the
openpi client on PYTHONPATH). The policy runs in openpi's own venv (vla/openpi/.venv, JAX) as openpi's unmodified
websocket policy server (scripts/serve_policy.py). By default every eval worker starts its own server on a free local
port and talks only to it (queries never queue behind other workers, and each worker's sampling-noise sequence depends
only on its own queries); `--openpi_server host:port` uses one already running server instead.

The episode loop stays the one of the other codebases: VLA-Adapter's run_libero_eval.run_episode (same init states,
TASK_MAX_STEPS, num_steps_wait=10 with the dummy action, success = env `done`, exception -> failure). Only the three
module-level functions it calls are replaced, each by the official openpi LIBERO client's code
(openpi/examples/libero/main.py):
  prepare_observation: rotate both cameras 180 deg, image_tools.resize_with_pad to 224 (PIL bilinear), uint8;
                       state = eef pos (3) + axis-angle of the eef quaternion (3) + gripper qpos (2)
  get_action:          {"observation/image", "observation/wrist_image", "observation/state", "prompt"} -> server ->
                       the first replan_steps (5) actions of the returned chunk (pi05_libero: 10, pi0_libero: 50)
  process_action:      identity; openpi outputs env-convention actions (gripper -1 open / +1 close), which the
                       official client sends to env.step unchanged (VLA-Adapter's version rescales and flips the gripper)
cfg.num_open_loop_steps = replan_steps, so run_episode's deque(maxlen=num_open_loop_steps) holds exactly those actions.
Because parallel_eval's wrappers are installed on E.prepare_observation / E.get_action / env after setup() runs, the
plug-ins (--feedback_cal, --state_cal, --view_norm, --corrupt, ...) act exactly as for the other codebases.
"""

import ctypes
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

VLA_ROOT = Path(__import__("os").environ["VLA_HOME"])
OPENPI_ROOT = VLA_ROOT / "openpi"
OPENPI_PYTHON = OPENPI_ROOT / ".venv/bin/python"
RESIZE_SIZE = 224        # official client: Args.resize_size
REPLAN_STEPS = 5         # official client: Args.replan_steps
SERVER_TIMEOUT_S = 1800  # model load + first-call compile; a dead server is detected immediately


class OpenpiPolicy:
    """Websocket client of one openpi policy server, plus per-episode query timing."""

    def __init__(self, host, port, server_proc=None):
        import websockets.sync.client
        from openpi_client import msgpack_numpy, websocket_client_policy

        class Client(websocket_client_policy.WebsocketClientPolicy):
            # Same as openpi's client except keepalive pings are off: openpi's server runs inference inside its asyncio
            # handler, so it cannot answer pings while a call runs, and the first call (XLA compilation) takes longer
            # than websockets' 20 s ping timeout -> the client dropped the connection (1011) mid-episode.
            def _wait_for_server(self):
                conn = websockets.sync.client.connect(self._uri, compression=None, max_size=None, ping_interval=None)
                return conn, msgpack_numpy.unpackb(conn.recv())

        self.client = Client(host, port)
        self.server_proc = server_proc
        self.metadata = self.client.get_server_metadata()
        self.timing = []   # (client round-trip ms, server infer ms) per query of the current episode

    def warmup(self):
        """One query with a dummy LIBERO observation (shapes as in the episodes) so that XLA compiles before the first
        episode. It advances the server's sampling RNG by one split (see PI0_SETUP.md)."""
        t0 = time.perf_counter()
        self.client.infer({"observation/image": np.zeros((RESIZE_SIZE, RESIZE_SIZE, 3), np.uint8),
                           "observation/wrist_image": np.zeros((RESIZE_SIZE, RESIZE_SIZE, 3), np.uint8),
                           "observation/state": np.zeros(8), "prompt": "warm up"})
        return time.perf_counter() - t0

    def infer(self, element):
        t0 = time.perf_counter()
        out = self.client.infer(element)
        self.timing.append((1000 * (time.perf_counter() - t0), float(out.get("server_timing", {}).get("infer_ms", np.nan))))
        return out

    def episode_stats(self):
        """Per-episode summary for episodes.jsonl: queries, median round-trip / server-inference ms (first query of a
        worker includes XLA compilation, hence the median)."""
        if not self.timing:
            return {"n": 0}
        rt, inf = np.array(self.timing).T
        return {"n": len(rt), "ms_per_query": round(float(np.median(rt)), 1), "infer_ms": round(float(np.nanmedian(inf)), 1),
                "ms_max": round(float(rt.max()), 1)}


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _die_with_parent():
    # The server must not outlive its eval worker, even if the worker is killed with SIGKILL.
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def start_server(config_name, ckpt_dir, log_path):
    """Launch openpi's serve_policy.py (openpi venv, unmodified) for one checkpoint on a free local port and wait until
    it accepts connections. Returns (port, process)."""
    assert OPENPI_PYTHON.exists(), f"openpi venv missing: {OPENPI_PYTHON} (see PI0_SETUP.md)"
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
    # JAX would otherwise reserve 75% of the GPU at start-up; the GPU is shared with the other eval workers.
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("OPENPI_DATA_HOME", str(VLA_ROOT / "openpi_assets"))
    # Persistent XLA compilation cache: the first call compiles for ~2 min per server; later servers reuse the result.
    env.setdefault("JAX_COMPILATION_CACHE_DIR", str(VLA_ROOT / "openpi_assets/jax_cache"))
    cmd = [str(OPENPI_PYTHON), str(OPENPI_ROOT / "scripts/serve_policy.py"), "--port", str(port),
           "policy:checkpoint", "--policy.config", config_name, "--policy.dir", str(ckpt_dir)]
    log = open(log_path, "a")
    log.write(f"\n# {time.strftime('%F %T')} {' '.join(cmd)}\n"); log.flush()
    proc = subprocess.Popen(cmd, cwd=OPENPI_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                            preexec_fn=_die_with_parent)
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            tail = Path(log_path).read_text().splitlines()[-30:]
            raise RuntimeError(f"openpi server exited with code {proc.returncode}; log tail:\n" + "\n".join(tail))
        try:  # openpi's server answers GET /healthz once the policy is loaded and the socket is listening
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2).read()
            break
        except OSError:
            if time.time() - t0 > SERVER_TIMEOUT_S:
                proc.terminate()
                raise TimeoutError(f"openpi server not up after {SERVER_TIMEOUT_S}s (see {log_path})")
            time.sleep(2)
    print(f"[openpi] server pid {proc.pid} on port {port} up after {time.time() - t0:.0f}s", flush=True)
    return port, proc


def resolve(args):
    """(config name, checkpoint dir) from --ckpt and --openpi_config. --ckpt is a checkpoint dir (openpi layout:
    params/ + assets/) or a bare name such as pi05_libero, looked up under openpi_assets/openpi-assets/checkpoints."""
    ckpt = Path(args.ckpt)
    if not ckpt.is_dir():
        ckpt = VLA_ROOT / "openpi_assets/openpi-assets/checkpoints" / args.ckpt
    assert (ckpt / "params").is_dir(), f"not an openpi checkpoint dir: {ckpt}"
    return args.openpi_config or ckpt.name, ckpt.resolve()


def setup(E, args, out):
    """Patch VLA-Adapter's run_libero_eval module E for openpi and connect to (or start) the policy server.
    Returns (cfg, policy). Must run before parallel_eval installs its wrappers on E.get_action / E.prepare_observation."""
    from openpi_client import image_tools

    def prepare_observation(obs, resize_size):
        """Official openpi LIBERO client preprocessing (examples/libero/main.py)."""
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])           # rotate 180 deg as in training
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        observation = {
            "full_image": image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize_size, resize_size)),
            "wrist_image": image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, resize_size, resize_size)),
            # E.quat2axisangle is the same robosuite copy as the client's _quat2axisangle
            "state": np.concatenate((obs["robot0_eef_pos"], E.quat2axisangle(obs["robot0_eef_quat"]),
                                     obs["robot0_gripper_qpos"])),
        }
        return observation, img  # replay frame: the rotated full-resolution image, as for the other codebases

    def get_action(cfg, model, obs, task_description, **_unused):
        """One server query -> the first replan_steps actions of the chunk (official client: action_chunk[:replan_steps])."""
        element = {
            "observation/image": np.ascontiguousarray(obs["full_image"], dtype=np.uint8),
            "observation/wrist_image": np.ascontiguousarray(obs["wrist_image"], dtype=np.uint8),
            "observation/state": np.asarray(obs["state"]),
            "prompt": str(task_description),
        }
        chunk = model.infer(element)["actions"]
        assert len(chunk) >= cfg.num_open_loop_steps, \
            f"replan every {cfg.num_open_loop_steps} steps, but the policy only predicts {len(chunk)} steps"
        return [np.asarray(a) for a in chunk[:cfg.num_open_loop_steps]]

    def process_action(action, model_family):
        return np.asarray(action)  # official client: env.step(action.tolist()) with the raw policy output

    E.prepare_observation, E.get_action, E.process_action = prepare_observation, get_action, process_action

    cfg = E.GenerateConfig(
        model_family="openpi",              # only read by the replaced process_action and by no-op dummy/env helpers
        pretrained_checkpoint=args.ckpt,
        use_proprio=True,
        num_open_loop_steps=REPLAN_STEPS,
        task_suite_name=args.suite,
        num_trials_per_task=args.trials,
        seed=args.seed,
    )
    if args.openpi_server:
        host, port = args.openpi_server.rsplit(":", 1)
        policy = OpenpiPolicy(host, int(port))
    else:
        config_name, ckpt_dir = resolve(args)
        port, proc = start_server(config_name, ckpt_dir, Path(out) / f"openpi_server{args.worker_id}.log")
        policy = OpenpiPolicy("127.0.0.1", port, proc)
    print(f"[openpi] warm-up query (compilation) {policy.warmup():.1f}s", flush=True)
    print(f"[openpi] connected; server metadata {policy.metadata}; replan_steps={cfg.num_open_loop_steps} "
          f"resize={RESIZE_SIZE}", flush=True)
    return cfg, policy
