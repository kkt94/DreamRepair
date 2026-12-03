# vla_rl: LIBERO dataset that conditions on the *commanded* VLA action (what a policy emits during RL), not on the
# realized end-effector displacement used by the Bridge example. Annotations from vla_rl/tools/rlds_to_cosmos.py.
import numpy as np
import torch

from cosmos_predict2._src.predict2.action.datasets.dataset_local import Dataset_3D


class Dataset_LIBERO_Cmd(Dataset_3D):
    """Same sampling/video pipeline as Dataset_3D; the action between frames k-1 and k is the sum of the LIBERO
    commands executed in between (fps_downsample_ratio of them), gripper = last command. Commands are already in
    [-1, 1], so no extra scaling (c_act_scaler = 1)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.c_act_scaler = torch.ones(7, dtype=torch.float64)

    def _get_robot_states(self, label, frame_ids):
        return np.asarray(label["action"], dtype=np.float64), np.asarray(frame_ids)

    def _get_actions(self, all_cmd, frame_ids, accumulate_action):
        action = np.zeros((self.sequence_length - 1, self.action_dim))
        for k in range(1, self.sequence_length):
            seg = all_cmd[frame_ids[k - 1]:frame_ids[k]]
            action[k - 1, :6] = seg[:, :6].sum(0)
            action[k - 1, 6] = seg[-1, 6]
        return torch.from_numpy(action)


    def __getitem__(self, index, cam_id=None, return_video=False):
        """CPU-only version of Dataset_3D.__getitem__ (no .cuda() calls), so the DataLoader can use worker processes;
        the trainer moves the batch to the GPU."""
        import json, random
        if self.mode != "train":
            np.random.seed(index); random.seed(index)
        sample = self.samples[index]; ann_file = sample["ann_file"]; frame_ids = sample["frame_ids"]
        with open(ann_file, "r") as f:
            label = json.load(f)
        a, g = self._get_robot_states(label, frame_ids)
        actions = self._get_actions(a, g, self.accumulate_action) * self.c_act_scaler
        video, _ = self._get_obs(label, frame_ids, cam_id, pre_encode=False)
        return {
            "action": actions.float(),
            "video": video.permute(1, 0, 2, 3).to(dtype=torch.uint8),
            "annotation_file": ann_file,
            "__key__": label["episode_id"],
            "t5_text_embeddings": torch.zeros(512, 1024, dtype=torch.bfloat16),
            "ai_caption": "",
            "t5_text_mask": torch.ones(512, dtype=torch.int64),
            "fps": 4,
            "image_size": 256 * torch.ones(4),
            "num_frames": self.sequence_length,
            "padding_mask": torch.zeros(1, 256, 256),
        }


def load_libero_cmd_action_fn():
    """Inference-time action loader for LIBERO annotations: the commanded actions (as in training), summed over
    fps_downsample_ratio steps with the last gripper command; returns the same dict as load_default_action_fn."""
    import mediapy

    def load_fn(json_data, video_path, args):
        cmd = np.asarray(json_data["action"], dtype=np.float32)
        r = max(1, int(args.fps_downsample_ratio))
        n = (len(cmd) - 1) // r
        acts = np.zeros((n, 7), dtype=np.float32)
        for k in range(n):
            seg = cmd[k * r:(k + 1) * r]
            acts[k, :6] = seg[:, :6].sum(0); acts[k, 6] = seg[-1, 6]
        video_array = mediapy.read_video(video_path)
        return {"actions": acts, "initial_frame": video_array[args.start_frame_idx], "video_array": video_array,
                "video_path": video_path}

    return load_fn
