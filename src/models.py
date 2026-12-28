"""Small sequence models that predict the next H action vectors.

All models take
    ctx : float32 [B, STATE_DIM]          state at tick t
    hist: float32 [B, HIST_LEN, ACTION_DIM] actions at t-HIST_LEN+1 .. t
and return
    out : float32 [B, H, ACTION_DIM]      predicted actions for t+1 .. t+H

The output is split by the loss into 4 numeric dims (d_pitch, d_yaw,
forward_move, left_move) and 11 button dims.
"""
import math

import torch
import torch.nn as nn

from .common import ACTION_DIM, NUMERIC_ACTIONS, STATE_DIM


class MLP(nn.Module):
    def __init__(self, horizon, hist_len, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        self.horizon = horizon
        in_dim = STATE_DIM + hist_len * ACTION_DIM
        mods = []
        d = in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        mods += [nn.Linear(d, horizon * ACTION_DIM)]
        self.net = nn.Sequential(*mods)

    def forward(self, ctx, hist):
        x = torch.cat([ctx, hist.reshape(hist.shape[0], -1)], dim=1)
        return self.net(x).view(-1, self.horizon, ACTION_DIM)


class _RNNBase(nn.Module):
    rnn_type = "gru"

    def __init__(self, horizon, hist_len, hidden=128, layers=1, dropout=0.1):
        super().__init__()
        self.horizon = horizon
        rnn = nn.GRU if self.rnn_type == "gru" else nn.LSTM
        self.rnn = rnn(ACTION_DIM, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + STATE_DIM, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, horizon * ACTION_DIM))

    def forward(self, ctx, hist):
        out, _ = self.rnn(hist)
        x = torch.cat([ctx, out[:, -1]], dim=1)
        return self.head(x).view(-1, self.horizon, ACTION_DIM)


class GRU(_RNNBase):
    rnn_type = "gru"


class LSTM(_RNNBase):
    rnn_type = "lstm"


class TCN(nn.Module):
    """Causal dilated convolutions over the action history."""

    def __init__(self, horizon, hist_len, hidden=64, layers=3, dropout=0.1):
        super().__init__()
        self.horizon = horizon
        chans = [ACTION_DIM] + [hidden] * layers
        mods = []
        for i in range(layers):
            dilation = 2 ** i
            mods += [
                nn.Conv1d(chans[i], chans[i + 1], kernel_size=3,
                          padding=dilation, dilation=dilation),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
        self.conv = nn.Sequential(*mods)
        self.head = nn.Sequential(
            nn.Linear(hidden + STATE_DIM, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, horizon * ACTION_DIM))

    def forward(self, ctx, hist):
        x = hist.transpose(1, 2)          # [B, A, T]
        x = self.conv(x)[..., -1]         # causal: last position sees all past
        x = torch.cat([ctx, x], dim=1)
        return self.head(x).view(-1, self.horizon, ACTION_DIM)


class Transformer(nn.Module):
    def __init__(self, horizon, hist_len, hidden=64, layers=2, heads=4,
                 dropout=0.1):
        super().__init__()
        self.horizon = horizon
        self.proj = nn.Linear(ACTION_DIM, hidden)
        self.pos = nn.Parameter(torch.randn(1, hist_len, hidden) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 2,
            dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Sequential(
            nn.Linear(hidden + STATE_DIM, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, horizon * ACTION_DIM))

    def forward(self, ctx, hist):
        x = self.proj(hist) + self.pos
        x = self.enc(x).mean(dim=1)
        x = torch.cat([ctx, x], dim=1)
        return self.head(x).view(-1, self.horizon, ACTION_DIM)


MODELS = {"mlp": MLP, "gru": GRU, "lstm": LSTM, "tcn": TCN,
          "transformer": Transformer}


def build_model(name, horizon, hist_len, **kw):
    if name not in MODELS:
        raise ValueError(f"unknown model {name}")
    if name != "transformer":
        kw.pop("heads", None)
    return MODELS[name](horizon, hist_len, **kw)
