'''
reparam trick block fixed -- linear_layer_4 now projects hidden_dim -> dim_to_downproject_cls_out,
and mu/logvar are sliced from the feature dim (dim=1), not the batch dim.

Fixed issues:
1. Added posn embeds to CLS and Jointt
2. Fixed params for seq first processing via tf

NOTE: The below one is written to handle batch sizes!!
'''

# From:
# nn.Transformer - https://docs.pytorch.org/docs/2.13/generated/torch.nn.Transformer.html
# nn.Parameter - https://docs.pytorch.org/docs/2.13/generated/torch.nn.parameter.Parameter.html
# nn.Linear - https://docs.pytorch.org/docs/2.13/generated/torch.nn.Linear.html

import torch
import torch.nn as nn
from sine_embeds import get_sinusoid_encoding_table
from torch.autograd import Variable

class CVAE_Encoder(nn.Module):
    def __init__(self,
                 num_of_dofs=14,
                 hidden_dim=512,
                 n_heads=8,
                 dim_ff=3200,
                 dropout=0.1,
                 dim_to_downproject_cls_out=64,
                 chunk_sz=100):
        super().__init__()

        self.num_of_dofs = int(num_of_dofs)
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.dim_ff = dim_ff
        self.dropout = dropout
        self.dim_to_downproject_cls_out = int(dim_to_downproject_cls_out)
        self.chunk_sz = chunk_sz

        self.cls_token = nn.Parameter(torch.randn(self.hidden_dim))

        # Weights to project the action seq
        self.proj_action_space = nn.Linear(self.num_of_dofs, self.hidden_dim)

        # fixed (non-learned) sin-cos table: [1, 1+1+chunk_sz, hidden_dim] -> row 0 = CLS, row 1 = qpos, rest = action tokens
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1 + 1 + self.chunk_sz, self.hidden_dim))

        # Weights to project the joints
        self.proj_joint_space = nn.Linear(self.num_of_dofs, self.hidden_dim)

        self.tf_encoders = nn.TransformerEncoder(num_layers=4,
                                                 encoder_layer=nn.TransformerEncoderLayer(nhead=self.n_heads,
                                                                                          d_model=self.hidden_dim,
                                                                                          activation="relu",
                                                                                          # in pytorch, activation fn defaults to ReLU
                                                                                          dim_feedforward=self.dim_ff,
                                                                                          dropout=self.dropout))

        # hidden_dim (transformer output) -> dim_to_downproject_cls_out (64), later split into mu/logvar of dim_z=32 each
        self.linear_layer_4 = nn.Linear(self.hidden_dim, self.dim_to_downproject_cls_out)

    def reparametrize(self, mu, logvar):
        std = logvar.div(2).exp()                            # this one first divides all var's by 2 and the exponentiates
        # TODO (Anshu-man567): Variable is a no-op since PyTorch 0.4 (it does NOT make eps trainable; that's nn.Parameter).
        #  eps must stay plain noise (grads flow via mu/std = the reparam trick). Replace with eps = torch.randn_like(std)
        #  and drop the `from torch.autograd import Variable` import.
        eps = Variable(std.data.new(std.size()).normal_())   # Gets the size of #std, creates a new uninitialized tensor, fill in place drawn from N(0, 1)
        return mu + std * eps

    def forward(self, joint_pos, action_seq):
        batch_size = action_seq.shape[0]
        chunk_size = action_seq.shape[1]

        # CLS Token : Get Posn Embeds, Expand the output of linear projectn, Apply embeds
        cls_pos_embed = (self.pos_table[:, 0, :]).expand(batch_size, -1, -1)
        embed_cls = cls_pos_embed + self.cls_token.expand(batch_size, 1, -1)            # (bs, 1, hidden_dim)

        # Joint Posn Token : Get Posn Embeds, Expand the output of linear projectn, Apply embeds
        joint_pos_embed = (self.pos_table[:, 1, :]).expand(batch_size, -1, -1)
        # seq=1 is what we unsqueeze here, input is already [bs, <data>]
        embed_joints = joint_pos_embed + self.proj_joint_space(joint_pos).unsqueeze(1)  # (bs, seq=1, dim)

        # slice to the actual action-chunk length (rows 0,1 of pos_table are CLS/qpos, so action starts at row 2)
        action_pos_embed = (self.pos_table[:, 2:(2+chunk_size), :]).expand(batch_size, -1, -1)
        embed_action = action_pos_embed + self.proj_action_space(action_seq)            # (bs, seq=chunk_size, hidden_dim)

        # print("embed_cls", embed_cls.size(), "embed_joints", embed_joints.size(), "embed_action", embed_action.size())

        full_input = torch.cat([embed_cls, embed_joints, embed_action], dim=1)  # (bs, 2+seq, hidden_dim)
        full_input = full_input.permute(1, 0, 2)  # -> (2+seq, bs, hidden_dim), TransformerEncoder default is seq-first
        # print("full_input to the TF encoder from CVAE Encoder", full_input.shape)

        full_output_all = self.tf_encoders(full_input)
        # print("full output", full_output_all.shape)
        full_output = full_output_all[0]

        z_distn = self.linear_layer_4(full_output)  # (bs, dim_to_downproject_cls_out)
        half = self.dim_to_downproject_cls_out // 2  # split the feature dim (not batch dim) in two
        z_mean = z_distn[:, :half]
        # NOTE: despite the name, z_std holds log(sigma^2) (the log-variance), not the std.
        # Why predict the log-variance: linear_layer_4 outputs an unconstrained real number, but a
        # variance must be > 0. Reading the output as log(var) means exp() maps any value to a valid
        # positive variance, so no clamping / softplus is needed, and the KL term (which has a
        # log(var) in it) can use it directly. Downstream: reparametrize() does std = exp(logvar / 2),
        # and loss_fn takes it as z_logvar. An output of 0 means var = 1, i.e. the N(0, I) prior.
        z_std = z_distn[:, half:]

        z = self.reparametrize(z_mean, z_std)

        return z, z_mean, z_std


# embed_joints torch.Size([5, 1, 512])
# action_pos torch.Size([1, 102, 512]) torch.Size([1, 5, 512]) torch.Size([5, 100, 2])

if __name__ == "__main__":
    print(CVAE_Encoder(num_of_dofs=2))