"""Matched conditional CNN material regressors. No materials model is initialized from saved weights."""

import torch
from torch import nn
from torch.nn import functional as F


def conv(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(o), nn.GELU()
    )


class Maps(nn.Module):
    # First convolution combines every 5x5 patch, without dropping any border.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, 5, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            conv(16, 32),
            conv(32, 48),
            conv(48, 64),
        )
        self.mix = nn.Sequential(nn.Linear(5 * 8 * 64, 128), nn.LayerNorm(128), nn.GELU())

    def forward(self, x):
        v = self.net(x[:, None].contiguous(memory_format=torch.channels_last))
        return self.mix(v.permute(0, 2, 3, 1).flatten(1))


class Inverse(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.mask = Maps()
        self.geom = nn.Sequential(
            nn.Linear(209 + 16, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 128)
        )
        self.moment = nn.Sequential(nn.Linear(4 + 16, 64), nn.GELU(), nn.Linear(64, 64))
        self.fuse = nn.Sequential(
            nn.Linear(128 + 128 + 64 + 128 + 16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.out = nn.Linear(128, 32)
        if key in "DEF":
            self.dose = Maps()

    def forward(self, mask, geo, cond, q, dose):
        c = self.mask(mask)
        z = self.geom(torch.cat([geo, cond], 1))
        aux = (
            self.moment(torch.cat([q, cond], 1)) if self.key in "ABCF" else c.new_zeros(len(c), 64)
        )
        field = self.dose(dose) if self.key in "DEF" else c.new_zeros(len(c), 128)
        h = self.fuse(torch.cat([c, z, aux, field, cond], 1))
        return (self.out(h).float().reshape(-1, 16, 2) * cond[:, :, None]).sum(1)


def surrogate():
    net = nn.Sequential(
        nn.Linear(18, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 64),
        nn.SiLU(),
        nn.Linear(64, 10),
    )
    return net


def physical_loss(net, y, cond, mu, sd, q, shape):
    out = net(torch.cat([((y - mu) / sd).clamp(-5, 5), cond], 1))
    return 0.5 * (
        F.smooth_l1_loss(out[:, :4], q, beta=0.15) + F.smooth_l1_loss(out[:, 4:], shape, beta=0.15)
    )
