"""SwingEventNet: a small non-causal temporal convolutional network over pose features.

Input  (B, F, T) features from features.clip_features.
Output (B, 8, T) one logit per event per frame. Each event row is a softmax over time:
"where in this clip is the top of the backswing?". That matches how GolfDB is scored
(argmax over the clip per event) and lets the decoder enforce event order.

Layers are chosen so the TypeScript forward pass stays simple: 1D convolutions with
BatchNorm (folded into the conv at export), ReLU and residual adds. Dilations 1..128 give a
receptive field of 511 frames, enough to see a whole slow-motion swing from any frame.
"""
import torch
from torch import nn

from features import NUM_FEATURES

NUM_EVENTS = 8


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.bn = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(torch.relu(self.bn(self.conv(x))))


class SwingEventNet(nn.Module):
    def __init__(self, ch: int = 64, dilations: tuple = (1, 2, 4, 8, 16, 32, 64, 128),
                 dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Conv1d(NUM_FEATURES, ch, 1)
        self.inp_bn = nn.BatchNorm1d(ch)
        self.blocks = nn.ModuleList([ResBlock(ch, d, dropout) for d in dilations])
        self.head = nn.Conv1d(ch, NUM_EVENTS, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """mask (B, T) marks real frames of a padded batch; None means no padding.

        Zeroing the padded frames after every layer makes each conv see zeros past the end of
        the clip, exactly like the zero padding a single unpadded clip gets at inference.
        """
        m = None if mask is None else mask[:, None, :].to(x.dtype)
        h = torch.relu(self.inp_bn(self.inp(x)))
        for b in self.blocks:
            h = h if m is None else h * m
            h = b(h)
        return self.head(h if m is None else h * m)


def num_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
