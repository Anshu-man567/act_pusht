import torch
from torch.utils.data import Dataset, DataLoader
import zarr
import numpy as np
import sys
from pathlib import Path

# <repo root>/pusht_cchi_v7_replay.zarr, independent of the cwd (config.yaml can override it)
DEFAULT_ZARR_PATH = str(Path(__file__).resolve().parents[1] / "pusht_cchi_v7_replay.zarr")

'''
Dataset: from: https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html#creating-a-custom-dataset-for-your-file
This one is basically for first level data access

Dataset Loader: https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html#preparing-your-data-for-training-with-dataloaders
This is actually a wrapper over the data set usual to use some pre-defined methods to access dataset


Sampler: https://docs.pytorch.org/docs/2.14/data.html#data-loading-order-and-sampler
For a more custom level of sampling datasets, I havent read much on this though

'''


class CustomPushTDataset(Dataset):
    def __init__(self,
                 chunk_sz=100,
                 start_epi_idx=-1,
                 last_epi_idx=-1,
                 device=None,
                 dbg_mode=True,
                 preprocess=False,
                 postprocess=None,
                 zarr_dir_path=DEFAULT_ZARR_PATH):

        self.zarr_dir_path = zarr_dir_path
        self.zarr_root = zarr.open(zarr_dir_path, mode='r')
        self.chunk_sz = chunk_sz
        self.episode_ends = self.zarr_root['meta']['episode_ends'][:]
        self.dbg_mode = dbg_mode
        self.device = device

        self.start_epi_idx = start_epi_idx
        self.start_abs_idx = 0  # default init

        if self.start_epi_idx != -1:
            start_step, _ = self.get_range_fm_episode_idx(self.start_epi_idx)
            self.start_abs_idx = start_step

        self.last_epi_idx = last_epi_idx
        self.last_abs_idx = self.zarr_root['data']['state'].shape[0]  # default init

        # inclusive of the last epi (since we use the end step in last abs idx calcn)
        if self.last_epi_idx != -1:
            _, self.last_abs_idx = self.get_range_fm_episode_idx(self.last_epi_idx)
            self.last_abs_idx += 1  # have to do this cause of the way python splicing works...

        # self.last_abs_idx = self.last_abs_idx - 100  # -- limit the sampling from dataset to only include chunks that have 100 samples

        self.all_states = torch.tensor(self.zarr_root['data']['state'][
                                       self.start_abs_idx:self.last_abs_idx]).to(self.device)  # [agent_x, agent_y, block_x, block_y, block_angle]
        self.all_actions = torch.tensor(
            self.zarr_root['data']['action'][self.start_abs_idx:self.last_abs_idx]).to(self.device)  # Absolute [X, Y] targets
        self.all_cam_inputs = torch.tensor(self.zarr_root['data']['img'][self.start_abs_idx:self.last_abs_idx]).permute(
            0, 3, 1, 2) # .to(self.device)  # R, G, B

        # Applying ImageNet's preprocessing setp by default!
        # img = img.float() / 255.0                       # uint8 [0, 255] -> [0, 1]
        self.mean_cam_input = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) # .to(self.device)
        self.stddev_cam_input = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) # .to(self.device)
        # img = (img - mean) / std
        self.all_cam_inputs = (self.all_cam_inputs.float() / 255. - self.mean_cam_input) / self.stddev_cam_input

        self.mean_joint_state = self.stddev_joint_state = None
        self.mean_action = self.stddev_action = None
        self.norm_scale = 10.

        if postprocess is not None:
            # Code to parse the tuple with the joint and action
            f32 = dict(dtype=torch.float32)
            self.norm_scale = float(postprocess.get("scale", 10.))  # NEW
            self.mean_joint_state = torch.as_tensor(postprocess["state_mean"], **f32).to(self.device)
            self.mean_action = torch.as_tensor(postprocess["action_mean"], **f32).to(self.device)

            self.stddev_joint_state = torch.as_tensor(postprocess["state_std"], **f32).clamp(min=1e-2).to(self.device)
            self.stddev_action = torch.as_tensor(postprocess["action_std"], **f32).clamp(min=1e-2).to(self.device)

            self.apply_preprocess()
        elif preprocess:
            self.mean_joint_state = self.all_states.mean(dim=0)[:2].to(self.device)
            self.mean_action = self.all_actions.mean(dim=0).to(self.device)

            self.stddev_joint_state = self.all_states.std(dim=0)[:2].clamp(min=1e-2).to(self.device)
            self.stddev_action = self.all_actions.std(dim=0).clamp(min=1e-2).to(self.device)

            self.apply_preprocess()

        print("Sizes of input data",
              "start_idx", self.start_abs_idx,
              "last_idx", self.last_abs_idx,
              "all_states", self.all_states.shape,
              "all_actions", self.all_actions.shape,
              "all_cam_inputs", self.all_cam_inputs.shape,
              "mean_states", self.mean_joint_state,
              "mean_action", self.mean_action,
              "stddev_state", self.stddev_joint_state,
              "stddev_action", self.stddev_action)

        print("Dataset size", self.episode_ends.shape)

    def get_stats(self):
        return {"state_mean": self.mean_joint_state, "state_std": self.stddev_joint_state,
                "action_mean": self.mean_action, "action_std": self.stddev_action,
                "scale": self.norm_scale}

    def apply_preprocess(self):
        self.all_states[:, :2] = (self.all_states[:,
                                  :2] - self.mean_joint_state) / self.stddev_joint_state * self.norm_scale
        self.all_actions = (self.all_actions - self.mean_action) / self.stddev_action * self.norm_scale
        print("\033[92mINFO: The following dataset has been pre-processed!!\033[0m")

    def prep_obs(self, obs):
        img = torch.from_numpy(obs["pixels"]).permute(2, 0, 1)[None].float() / 255.
        img = (img - self.mean_cam_input) / self.stddev_cam_input
        pos = torch.from_numpy(np.asarray(obs["agent_pos"], dtype=np.float32))[None]
        if self.mean_joint_state is not None:
            pos = ((pos - self.mean_joint_state) / self.stddev_joint_state) * self.norm_scale
        return img, pos

    def to_pixels(self, chunk):
        chunk = chunk.detach().cpu()
        if self.mean_action is not None:
            chunk = (chunk / self.norm_scale) * self.stddev_action + self.mean_action
        return chunk

    def get_all_joint_states(self):
        return self.all_states

    def get_all_actions(self):
        return self.all_actions

    def get_all_cam_inputs(self):
        return self.all_cam_inputs

    def __len__(self):
        return self.all_states.shape[0]

    def __getitem__(self, t_idx):
        if t_idx > self.last_abs_idx or t_idx > self.__len__():
            print(f"ERROR: INVALID idx being accessed t_idx", t_idx, "last_abs_idx", self.last_abs_idx, file=sys.stderr)
            return torch.tensor(0), torch.tensor(0), torch.tensor(0)

        abs_idx = self.start_abs_idx + t_idx

        cam_input = self.all_cam_inputs[t_idx]

        # only till 2 because we only need agent's position (since our joint is the position itself, remember point robot)
        joint_pos = self.all_states[t_idx][:2]

        # fixed-length, zero-padded chunk (matches act/utils.py's EpisodicDataset) instead of
        # shrinking the slice near end_step -- keeps action_chunk.shape[1] == chunk_sz always,
        # which is what CVAE_Encoder's pos_table slicing assumes.
        epi_end = self.get_epi_end_fm_abs_idx(abs_idx)
        action_end = min(abs_idx + self.chunk_sz,
                         epi_end + 1) - self.start_abs_idx  # _1 because of python splicing shenanigans
        action_len = action_end - t_idx
        action_chunk = torch.zeros((self.chunk_sz, self.all_actions.shape[-1]), dtype=torch.float32).to(self.device)
        if self.dbg_mode:
            print("action stats bef", action_len, action_end, epi_end, abs_idx)
        action_chunk[:action_len] = self.all_actions[t_idx:action_end]
        # print("action stats", action_len, action_end)
        is_pad = torch.zeros(self.chunk_sz, dtype=torch.bool).to(self.device)
        is_pad[action_len:] = True  # NOTE: not consumed yet -- ACTPolicy.forward/CVAE_Encoder don't take is_pad

        if self.dbg_mode:
            print("I am here for t_idx =", t_idx, action_chunk.size(), joint_pos.size(), cam_input.size())
        return cam_input, joint_pos, action_chunk, is_pad

    def append_batch_dim(self, cam_input, joint_pos, action_chunk, is_pad):
        return cam_input.unsqueeze(0), joint_pos.unsqueeze(0), action_chunk.unsqueeze(0), is_pad.unsqueeze(0)

    def get_range_fm_episode_idx(self, episode_idx):
        start_step = 0 if episode_idx == 0 else self.episode_ends[episode_idx - 1]
        end_step = self.episode_ends[episode_idx] - 1
        return start_step, end_step

    # replace both abs_idx lookups (simpler, covers the last episode, no shadowed `len`)
    def get_epi_idx_fm_abs_idx(self, abs_idx):
        e = int(np.searchsorted(self.episode_ends, abs_idx, side="right"))  # episode_ends is exclusive
        return e if e < self.episode_ends.size else -1

    def get_epi_end_fm_abs_idx(self, abs_idx):  # returns the INCLUSIVE last frame
        e = self.get_epi_idx_fm_abs_idx(abs_idx)
        if e != -1:
            end_step = int(self.episode_ends[e]) - 1
            # if self.dbg_mode:
            #     print("end", end_step, "epi", e)
            return end_step
        return -1

if __name__ == "__main__":
    # chunk_sz = 100
    # dataset = CustomPushTDataset(chunk_sz=chunk_sz, last_epi_idx=10, dbg_mode=False)
    # cam_input, joint_pos, action_chunk = dataset.__getitem__(1000)
    # cam_input, joint_pos, action_chunk = dataset.__getitem__(1780)
    # print("Output of dataset, cam_input", cam_input.size(), "joint_pos", joint_pos.size(), "action_chunk", action_chunk.size())

    # batch_size = 5
    # dataset_loader = DataLoader(dataset, batch_size=batch_size)
    # cam_input, joint_pos, action_chunk = next(iter(dataset_loader))
    # print("Output of dataset, cam_input", cam_input.size(), "joint_pos", joint_pos.size(), "action_chunk", action_chunk.size())

    chunk_sz = 100
    dataset = CustomPushTDataset(chunk_sz=chunk_sz, start_epi_idx=5, last_epi_idx=10, dbg_mode=True, preprocess=True)
    cam_input, joint_pos, action_chunk = dataset.__getitem__(1000)
    cam_input, joint_pos, action_chunk = dataset.__getitem__(1780)
    print("Output of dataset, cam_input", cam_input.size(), "joint_pos", joint_pos.size(), "action_chunk",
          action_chunk.size())

    batch_size = 5
    dataset_loader = DataLoader(dataset, batch_size=batch_size)
    cam_input, joint_pos, action_chunk, _ = next(iter(dataset_loader))
    print("Output of dataset, cam_input", cam_input.size(), "joint_pos", joint_pos.size(), "action_chunk",
          action_chunk.size())

    ds_all = dataset
    ends = ds_all.episode_ends  # a dataset covering all episodes
    for k in range(len(ends)):
        s0, e0 = ds_all.get_range_fm_episode_idx(k)  # e0 is inclusive
        print("checking for epi", k, s0, e0, "diff = ", e0 - s0)
        assert ds_all.get_epi_end_fm_abs_idx(s0) == e0, ("first frame", k)
        assert ds_all.get_epi_end_fm_abs_idx(e0) == e0, ("last frame", k)
        assert e0 - s0 + 1 == ends[k] - (0 if k == 0 else ends[k - 1]), ("length", k)

    d0 = CustomPushTDataset(chunk_sz=100, start_epi_idx=0, last_epi_idx=0, dbg_mode=False)
    print(len(d0))  # expect 161
    _, _, ch, pad = d0[len(d0) - 1]  # last frame of episode 0
    print(int((~pad).sum()))  # expect 1 valid action (was 0 before the fix)