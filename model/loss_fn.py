from torch.distributions import Normal, kl_divergence
import torch.nn as nn
import torch

class CustomLossFn(nn.Module):
    def __init__(self, beta=10.0, batch_size=5, vector_dim=32):
        super().__init__()
        self.l_traj_pred = nn.MSELoss(reduction='none')
        self.beta = beta
        self.vector_dim = vector_dim

    # Assumes that the input is mean and log_variance (ie the model should learn to interpret it as the log value directly)!
    def forward(self, next_act, action_chunk, z_mean, z_logvar, is_pad):
        # print("predicted action", next_act)
        # print("GT action", action_chunk)
        l1 = self.l_traj_pred(next_act, action_chunk)
        l1 = (l1 * (~is_pad).unsqueeze(-1)).sum() / ((~is_pad).sum() * 2)
        z_std = torch.exp(0.5 * z_logvar)
        batch_size = action_chunk.shape[0]

        target_dist = Normal(torch.zeros_like(z_mean.view(batch_size, self.vector_dim)),
                             torch.ones_like(z_std.view(batch_size, self.vector_dim)))  # same device as the inputs

        predicted_dist = Normal(z_mean.view(batch_size, self.vector_dim), z_std.view(batch_size, self.vector_dim))

        kl_loss = torch.mean(kl_divergence(predicted_dist, target_dist).sum(dim=1))

        total_loss = l1 + (self.beta * kl_loss)

        return total_loss, l1, kl_loss

if __name__ == "__main__":
    print(CustomLossFn())