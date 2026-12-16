import torch
import torch.nn as nn

from cvae_encoder import CVAE_Encoder
from cvae_decoder import CVAE_Decoder


class ACTPolicy(nn.Module):
    def __init__(self, num_of_dofs=2, hidden_dim=512):
        super(ACTPolicy, self).__init__()
        self.num_of_dofs = num_of_dofs
        self.hidden_dim = hidden_dim
        self.cvae_encoder = CVAE_Encoder(num_of_dofs=self.num_of_dofs, hidden_dim=self.hidden_dim)
        self.cvae_decoder = CVAE_Decoder(num_of_dofs=self.num_of_dofs, hidden_dim=self.hidden_dim)

    def forward(self, joint_pos, cam_input, action_seq):
        batch_size = action_seq.shape[0]
        z_var = torch.zeros([batch_size, 1, 32])
        z_mean = torch.ones([batch_size, 1, 32])
        z_std = torch.zeros([batch_size, 1, 32])

        z_var, z_mean, z_std = self.cvae_encoder(joint_pos=joint_pos, action_seq=action_seq)

        action = self.cvae_decoder(var_z=z_var, joint_pos=joint_pos, cam_input=cam_input)
        # print("that's my type 222", type(action))

        return action, z_mean, z_std

    def decode(self, joint_pos, cam_input):
        # TODO (Anshu-man567): optimize this out
        dev = joint_pos.device

        batch_size = joint_pos.shape[0]
        z_var = torch.zeros([batch_size, 1, 32], device=dev)
        z_mean = torch.ones([batch_size, 1, 32], device=dev)
        z_std = torch.zeros([batch_size, 1, 32], device=dev)

        action = self.cvae_decoder(var_z=z_var, joint_pos=joint_pos, cam_input=cam_input)

        return action, z_mean, z_std

if __name__ == "__main__":
    print(ACTPolicy())