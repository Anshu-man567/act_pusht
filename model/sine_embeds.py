import numpy
import torch
import torchvision.models
from skimage.data import camera
from torchvision import models
from torch.autograd import Variable
from torch import nn
import math

def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = Variable(std.data.new(std.size()).normal_())
    return mu + std * eps

'''
sin-cos position embeddings, split by where each is used:

1D  -> get_sinusoid_encoding_table   : CVAE_Encoder's [CLS] + qpos + action token sequence
2D  -> Position2dEmbeddingSine       : CVAE_Decoder's ResNet feature map

USAGE NOTES
===========
1. CVAE_Encoder.sinu_pos_embed (currently `[]`)
   -> Use `get_sinusoid_encoding_table(1 + 1 + chunk_sz, hidden_dim)` (1x[CLS] + 1xqpos + chunk_sz action
      tokens). Register it with `self.register_buffer('pos_table', ...)` in __init__ (NOT a plain
      attribute/list) so it moves with .to(device) and is excluded from optimizer updates -- it's a fixed
      table, not a learned parameter. In forward(), slice it to match your concatenated
      [cls, joints, action] sequence length and ADD it to that sequence (it's an additive embedding,
      not something you concatenate).

2. CVAE_Decoder.sinu_pos_embed (currently `[]`)
   -> This one is spatial (per camera image), so use `Position2dEmbeddingSine` instead of the sinusoid
      table above. IMPORTANT: it must be computed BEFORE you flatten the CNN feature map, because it
      needs H and W to build the row/col grids. Your current code does:
          cam_features = self.feature_extractor(cam_input)
          cam_features = torch.flatten(cam_features, start_dim=1)   # <-- pos embed must be added before this
      but `resnet18(...)` with `.fc` deleted still runs avgpool internally (and `del self.feature_extractor.fc`
      actually breaks calling the model at all, since torchvision's ResNet.forward() still calls self.fc(x)).
      Minimal fix, no IntermediateLayerGetter/backbone-wrapper needed -- just drop the last 2 children
      (avgpool + fc) so it stops at the conv layers and keeps its spatial dims:
          resnet = torchvision.models.resnet18(weights="ResNet18_Weights.IMAGENET1K_V1")
          self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])  # -> [B, 512, H, W]
      Then: pos = Position2dEmbeddingSine(...)(features) (also [B, C, H, W]) -> flatten BOTH features
      and pos the same way -> add them.
'''

# --- from act/detr/models/detr_vae.py ------------------------------------------------------------
# Fixed (non-learned) 1D sinusoidal position table, used for a flat token sequence
# (e.g. [CLS] + qpos + action-chunk tokens in CVAE_Encoder). Use via self.register_buffer(...).
def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / (10000 ** (2 * (hid_j // 2) / d_hid)) for hid_j in range(d_hid)]

    import numpy as np
    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i     -> sin
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1  -> cos

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)  # [1, n_position, d_hid]


# --- from act/detr/models/position_encoding.py ----------------------------------------------------
# Fixed (non-learned) 2D sinusoidal position embedding for a [B, C, H, W] feature map.
# Must run on the feature map BEFORE it gets flattened (needs H, W to build the grid).
class Position2dEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor):
        # tensor: [B, C, H, W] feature map (e.g. straight from a ResNet stage)
        x = tensor

        '''
        x[0, [0]] — two different indexing operations combined

        This is really x[0, [0], :, :] (the trailing dims are implicit). It has two indices, and they behave differently:

        First index: 0 (plain integer)

        Selects batch element 0.
        A plain integer index removes/squeezes that dimension.
        So after this, you conceptually have shape (C, H, W) = (728, 15, 20).

        Second index: [0] (a list containing one integer)

        This is "fancy indexing" — indexing with a list/array instead of a bare integer.
        Fancy indexing does not squeeze the dimension, even though the list only has one element. It keeps it as a dimension of size 1.
        So instead of selecting channel 0 and dropping the channel axis (which x[0, 0] would do, giving shape (15, 20)), x[0, [0]] selects channel 0 but keeps it as an axis of size 1, giving shape (1, 15, 20).
        '''

        not_mask = torch.ones_like(x[0, [0]])  # no padding mask here -- single fixed image size
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)  # -> [B, 2*num_pos_feats, H, W]
        return pos


if __name__ == "__main__":
    hidden_dim = 512
    N_steps = hidden_dim // 2  # this is done cause they stack the embedding (see last line of fwd)
    print(Position2dEmbeddingSine(N_steps, normalize=True))
    print(hidden_dim)