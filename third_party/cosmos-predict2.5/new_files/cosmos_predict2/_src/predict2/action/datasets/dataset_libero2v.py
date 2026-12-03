"""vla_rl: two-view LIBERO commanded-action dataset. Each frame is the third-person view (cam 0) and the wrist view
(cam 1), each resized to video_size and concatenated along the width (as in ActionConditionedMultiViewDataset), so a
256x256 video_size gives 256x512 frames."""
import numpy as np
import torch

from cosmos_predict2._src.predict2.action.datasets.dataset_libero import Dataset_LIBERO_Cmd


class Dataset_LIBERO_Cmd2V(Dataset_LIBERO_Cmd):
    def _get_obs(self, label, frame_ids, cam_id, pre_encode):
        f0 = self._get_frames(label, frame_ids, cam_id=0, pre_encode=pre_encode)
        f1 = self._get_frames(label, frame_ids, cam_id=1, pre_encode=pre_encode)
        return torch.cat([f0, f1], dim=3), [0, 1]

    def __init__(self, *args, **kwargs):
        import os
        super().__init__(*args, **kwargs)
        self.c_act_scaler = torch.ones(int(os.environ.get("VLA_RL_ACTION_DIM", 7)), dtype=torch.float64)

    def _get_actions(self, all_cmd, frame_ids, accumulate_action):
        import os
        n = int(os.environ.get("VLA_RL_ACTION_DIM", 7))
        action = super()._get_actions(all_cmd, frame_ids, accumulate_action)
        if n == 7: return action
        extra = torch.from_numpy(np.stack([all_cmd[frame_ids[k]][7:n] for k in range(self.sequence_length - 1)]))
        return torch.cat([action.to(extra.dtype), extra], 1)

    def __getitem__(self, index, cam_id=None, return_video=False):
        data = super().__getitem__(index, cam_id, return_video)
        data["padding_mask"] = torch.zeros(1, *data["video"].shape[-2:])
        import os
        c = os.environ.get("VLA_RL_LATENTS")
        if c:
            data["latent_cache"] = torch.load(f"{c}/{data['__key__']}.pt", map_location="cpu")
        return data
