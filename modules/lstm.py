import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTMBlock(nn.Module):
    """
    A single Long-Short Term Memory (LSTM) Block.
    """
    def __init__(self, x_dim, h_dim):
        super().__init__()

        hx_dim = x_dim + h_dim

        self.forget_gate = nn.Sequential(
            nn.Linear(hx_dim, h_dim),
            nn.Sigmoid()
        )

        self.input_gate = nn.Sequential(
            nn.Linear(hx_dim, h_dim),
            nn.Sigmoid()
        )

        self.candidate_memory = nn.Sequential(
            nn.Linear(hx_dim, h_dim),
            nn.Tanh()
        )

        self.output_gate = nn.Sequential(
            nn.Linear(hx_dim, h_dim),
            nn.Sigmoid()
        )

    def forward(self, x, h_prev, c_prev):
        hx = torch.cat([h_prev, x], dim=-1)

        f = self.forget_gate(hx)
        i = self.input_gate(hx)
        c_hat = self.candidate_memory(hx)
        o = self.output_gate(hx)

        # new memory
        c = f * c_prev + i * c_hat
        # new hidden state
        h = o * F.tanh(c)

        return h, c


if __name__ == "__main__":
    # x = torch.rand(1, 10)
    # h_0 = torch.zeros(1, 20)
    # c_0 = torch.zeros(1, 20)

    # x_dim = x.shape[-1]
    # h_dim = h_0.shape[-1]

    # lstm_block = LSTMBlock(x_dim=x_dim, h_dim=h_dim)
    # out = lstm_block(x=x, h_prev=h_0, c_prev=c_0)
    # h, c = out
    # print(h)
    # print(c)

    pass