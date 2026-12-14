'''
This version is still suboptimal due to the view changes.
LOW PRIO but decide if seq first or batch sz first and update both CVAE Encoder/Decoder classes

Fixed issues:
1. Add query pos embeds for DETR as is in the arch
2.
'''

''' Archiving the sequence first version, PS: NOT YET '''
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from sine_embeds import Position2dEmbeddingSine

class CVAE_Decoder(nn.Module):
    def __init__(self,
                 num_of_dofs=14,
                 hidden_dim=512,
                 n_heads=8,
                 dim_ff=3200,
                 dropout=0.1,
                 dim_to_downproject_cls_out=64,
                 dim_z=32,
                 batch_size=1,
                 chunk_sz=100):

        super().__init__()

        self.num_of_dofs = num_of_dofs
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.dim_ff = dim_ff
        self.dropout = dropout
        self.dim_to_downproject_cls_out = dim_to_downproject_cls_out
        self.dim_z = dim_z
        self.chunk_sz = chunk_sz

        resnet = torchvision.models.resnet18(weights="ResNet18_Weights.IMAGENET1K_V1")

        # # 2. Freeze all parameters at once
        # for param in model.parameters():
        #     param.requires_grad = False

        # # 3. Replace the final layer (This is automatically UNfrozen)
        # num_features = model.fc.in_features
        # model.fc = nn.Linear(num_features, 10)  # Replace 10 with your number of classes

        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])  # drop avgpool+fc -> [B, 512, H, W]
        self.feature_extractor.eval()

        # 2D sin-cos pos embed needs H,W from the feature map, so it runs BEFORE any flattening
        self.pos_embed_2d = Position2dEmbeddingSine(num_pos_feats=self.hidden_dim // 2, normalize=True)
        if not self.hidden_dim == 512:
            self.input_proj = nn.Conv2d(512, self.hidden_dim, kernel_size=1)  # resnet18's 512ch -> hidden_dim

        # Weights to project the action seq
        self.linear_layer_6 = nn.Linear(self.num_of_dofs, self.hidden_dim)

        # Weights to project the joints
        self.linear_layer_7 = nn.Linear(self.dim_z, self.hidden_dim)

        self.tf_encoders = nn.TransformerEncoder(num_layers=4,
                                                 encoder_layer=nn.TransformerEncoderLayer(nhead=self.n_heads,
                                                                                          d_model=self.hidden_dim,
                                                                                          dim_feedforward=self.dim_ff,
                                                                                          dropout=self.dropout))

        self.tf_decoders = nn.TransformerDecoder(num_layers=7,
                                                 decoder_layer=nn.TransformerDecoderLayer(nhead=self.n_heads,
                                                                                          d_model=self.hidden_dim,
                                                                                          dim_feedforward=self.dim_ff,
                                                                                          dropout=self.dropout))

        self.linear_layer_8 = nn.Linear(self.hidden_dim, self.num_of_dofs)

        self.query_embed = nn.Embedding(self.chunk_sz, self.hidden_dim)

    # # CLS Token : Get Posn Embeds, Expand the output of linear projectn, Apply embeds
    #        cls_pos_embed = (self.pos_table[:, 0, :]).expand(batch_size, -1, -1)
    #        embed_cls = cls_pos_embed + self.cls_token.expand(batch_size, 1, -1)            # (bs, 1, hidden_dim)

    #        # Joint Posn Token : Get Posn Embeds, Expand the output of linear projectn, Apply embeds
    #        joint_pos_embed = (self.pos_table[:, 1, :]).expand(batch_size, -1, -1)
    #        # seq=1 is what we unsqueeze here, input is already [bs, <data>]
    #        embed_joints = joint_pos_embed + self.proj_joint_space(joint_pos).unsqueeze(1)  # (bs, seq=1, dim)

    #        # slice to the actual action-chunk length (rows 0,1 of pos_table are CLS/qpos, so action starts at row 2)
    #        action_pos_embed = (self.pos_table[:, 2:(2+chunk_size), :]).expand(batch_size, -1, -1)
    #        embed_action = action_pos_embed + self.proj_action_space(action_seq)            # (bs, seq=chunk_size, hidden_dim)

    def forward(self, joint_pos, cam_input, var_z):  # her var_z => z variable ie latent var
        # print("dec inputs", joint_pos.size(), cam_input.size(), var_z.size())

        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        cam_input = normalize(cam_input)

        cam_features = self.feature_extractor(cam_input)  # [B, 512, H, W] -- still spatial
        cam_pos = self.pos_embed_2d(cam_features)  # [B, hidden_dim, H, W]
        if not self.hidden_dim == 512:
            cam_features = self.input_proj(cam_features)  # [B, hidden_dim, H, W]
        cam_features = cam_features + cam_pos  # additive, same shape now
        B, C, H, W = cam_features.shape
        cam_features = cam_features.flatten(2).permute(2, 0,
                                                       1)  # -> [H*W, B, hidden_dim], seq-first (tf_encoders default)

        embed_joints = self.linear_layer_6(joint_pos).view(1, B, self.hidden_dim)  # 1 token: [1, B, hidden_dim]

        embed_z = self.linear_layer_7(var_z).view(1, B, self.hidden_dim)  # 1 token: [1, B, hidden_dim]

        # torch.cat (not Tensor.concat -- tensors have no such method) takes a LIST of tensors, all
        # matching on every dim except the one you're concatenating along (dim=0 here, the seq dim)
        full_input = torch.cat([cam_features, embed_joints, embed_z], dim=0)  # -> [H*W+2, B, hidden_dim]

        out_tf_encoded = self.tf_encoders(full_input)

        out_tf_decoded = self.tf_decoders(memory=out_tf_encoded,
                                          tgt=self.query_embed.weight.unsqueeze(1).repeat(1, B, 1))

        action = self.linear_layer_8(out_tf_decoded[-self.chunk_sz:])

        # print("that's my type", type(action))

        return action

if __name__ == "__main__":
    print(CVAE_Decoder(num_of_dofs=2))