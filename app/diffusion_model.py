"""CIFAR-10 diffusion UNet and sampling for Assignment 4."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalEmbedding(nn.Module):
    def __init__(self, num_frequencies=16):
        super().__init__()
        frequencies = torch.exp(
            torch.linspace(0.0, math.log(1000.0), num_frequencies)
        )
        self.register_buffer(
            "angular_speeds",
            (2.0 * math.pi * frequencies).view(1, -1, 1, 1),
        )

    def forward(self, noise_variances):
        angles = noise_variances * self.angular_speeds
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1
        )

    def forward(self, x):
        residual = self.projection(x)
        x = F.silu(self.conv1(x))
        x = self.conv2(x)
        return x + residual


class DownBlock(nn.Module):
    def __init__(self, in_channels, width, block_depth=2):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels, width))
            in_channels = width
        self.pool = nn.AvgPool2d(kernel_size=2)

    def forward(self, x, skips):
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        return self.pool(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, width, block_depth=2):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(
                ResidualBlock(in_channels + width, width)
            )
            in_channels = width

    def forward(self, x, skips):
        x = F.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False
        )
        for block in self.blocks:
            x = torch.cat([x, skips.pop()], dim=1)
            x = block(x)
        return x


class DiffusionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Conv2d(3, 32, kernel_size=1)
        self.embedding = SinusoidalEmbedding(num_frequencies=16)

        self.down1 = DownBlock(in_channels=64, width=32)
        self.down2 = DownBlock(in_channels=32, width=64)
        self.down3 = DownBlock(in_channels=64, width=96)

        self.mid1 = ResidualBlock(96, 128)
        self.mid2 = ResidualBlock(128, 128)

        self.up1 = UpBlock(in_channels=128, width=96)
        self.up2 = UpBlock(in_channels=96, width=64)
        self.up3 = UpBlock(in_channels=64, width=32)

        self.final = nn.Conv2d(32, 3, kernel_size=1)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, noisy_images, noise_variances):
        skips = []
        x = self.initial(noisy_images)

        embedding = self.embedding(noise_variances)
        embedding = embedding.expand(
            -1, -1, noisy_images.shape[2], noisy_images.shape[3]
        )
        x = torch.cat([x, embedding], dim=1)

        x = self.down1(x, skips)
        x = self.down2(x, skips)
        x = self.down3(x, skips)

        x = self.mid1(x)
        x = self.mid2(x)

        x = self.up1(x, skips)
        x = self.up2(x, skips)
        x = self.up3(x, skips)

        return self.final(x)


def diffusion_schedule(diffusion_times):
    """Offset cosine schedule from the classroom example."""
    start_angle = math.acos(0.95)
    end_angle = math.acos(0.02)
    angles = start_angle + diffusion_times * (end_angle - start_angle)
    return torch.sin(angles), torch.cos(angles)


@torch.no_grad()
def sample_diffusion(model, initial_noise, steps=100):
    """Generate images in normalized space using an evaluation-mode model."""
    if steps < 1:
        raise ValueError("Sampling steps must be positive.")

    images = initial_noise
    batch_size = images.shape[0]

    for step in range(steps):
        times = images.new_full(
            (batch_size, 1, 1, 1), 1.0 - step / steps
        )
        noise_rates, signal_rates = diffusion_schedule(times)

        predicted_noise = model(images, noise_rates.square())
        predicted_images = (
            images - noise_rates * predicted_noise
        ) / signal_rates

        next_times = images.new_full(
            (batch_size, 1, 1, 1), 1.0 - (step + 1) / steps
        )
        next_noise_rates, next_signal_rates = diffusion_schedule(
            next_times
        )
        images = (
            next_signal_rates * predicted_images
            + next_noise_rates * predicted_noise
        )

    return predicted_images
