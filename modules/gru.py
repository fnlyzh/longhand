import torch
import torch.nn as nn
import torch.nn.functional as F

class GRUBlock(nn.Module):
    """
    Gated Recurrent Unit (GRU) block.
    """
    def __init__(self, x_dim, h_dim):
        super().__init__()

        xh_dim = x_dim + h_dim

        self.reset_gate = nn.Linear(xh_dim, h_dim)
        self.update_gate = nn.Linear(xh_dim, h_dim)
        
        self.candidate = nn.Linear(xh_dim, h_dim)

    def forward(self, x, h_prev):
        xh = torch.cat([x, h_prev], dim=-1)

        # reset gate
        z_reset_gate = F.sigmoid(self.reset_gate(xh))

        # update gate
        z_update_gate = F.sigmoid(self.update_gate(xh))

        # candidate hidden state
        h_hat = torch.cat([x, z_reset_gate * h_prev], dim=-1)
        h_hat = F.tanh(self.candidate(h_hat))

        # new hidden state
        h = h_prev * z_update_gate + (1 - z_update_gate) * h_hat

        return h


if __name__ == "__main__":
    x = torch.rand(1, 10)
    h0 = torch.rand(1, 20)

    x_dim = x.shape[-1]
    h_dim = h0.shape[-1]

    gru_block = GRUBlock(x_dim=x_dim, h_dim=h_dim)
    h = gru_block(x=x, h_prev=h0)
    print(h)

    pass