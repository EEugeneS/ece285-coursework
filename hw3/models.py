"""Time-conditioned residual U-Net for RGB noise prediction."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, time_dim):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, inputs), nn.SiLU(),
                                   nn.Conv2d(inputs, outputs, 3, padding=1))
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, outputs))
        self.second = nn.Sequential(nn.GroupNorm(8, outputs), nn.SiLU(),
                                    nn.Conv2d(outputs, outputs, 3, padding=1))
        self.skip = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x, time):
        h = self.first(x) + self.time(time)[:, :, None, None]
        return self.skip(x) + self.second(h)


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        self.heads = 4

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h*w).unbind(1)
        y = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2),
                                           v.transpose(-1, -2))
        return x + self.out(y.transpose(-1, -2).reshape(b, c, h, w))


class Level(nn.Module):
    def __init__(self, inputs, outputs, time_dim, attention=False):
        super().__init__()
        self.one = ResidualBlock(inputs, outputs, time_dim)
        self.two = ResidualBlock(outputs, outputs, time_dim)
        self.attention = Attention(outputs) if attention else nn.Identity()

    def forward(self, x, time):
        return self.attention(self.two(self.one(x, time), time))


class UNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        channels = [width, width*2, width*2, width*4]
        time_dim = width * 4
        self.time = nn.Sequential(nn.Linear(width, time_dim), nn.SiLU(),
                                  nn.Linear(time_dim, time_dim))
        self.input = nn.Conv2d(3, width, 3, padding=1)
        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        previous = width
        for i, channel in enumerate(channels):
            self.down.append(Level(previous, channel, time_dim, i >= 2))
            if i < 3:
                self.downsample.append(nn.Conv2d(channel, channel, 3, stride=2, padding=1))
            previous = channel
        self.middle = Level(channels[-1], channels[-1], time_dim, True)
        self.up = nn.ModuleList()
        for i in reversed(range(4)):
            self.up.append(Level(previous + channels[i], channels[i], time_dim, i >= 2))
            previous = channels[i]
        self.output = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(),
                                    nn.Conv2d(width, 3, 3, padding=1))

    def forward(self, x, t):
        frequencies = torch.exp(-math.log(10000) * torch.arange(
            self.width // 2, device=t.device, dtype=torch.float32) / (self.width // 2 - 1))
        angles = t.float()[:, None] * frequencies[None]
        time = self.time(torch.cat([angles.sin(), angles.cos()], dim=1))
        x = self.input(x)
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x, time)
            skips.append(x)
            if i < 3:
                x = self.downsample[i](x)
        x = self.middle(x, time)
        for layer, skip in zip(self.up, reversed(skips)):
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = layer(torch.cat([x, skip], dim=1), time)
        return self.output(x)
