"""CIFAR-10 energy model and Langevin sampling for Assignment 4."""

import torch
from torch import nn


def swish(x):
    return x * torch.sigmoid(x)


class EnergyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(
            3, 16, kernel_size=5, stride=2, padding=2
        )
        self.conv2 = nn.Conv2d(
            16, 32, kernel_size=3, stride=2, padding=1
        )
        self.conv3 = nn.Conv2d(
            32, 64, kernel_size=3, stride=2, padding=1
        )
        self.conv4 = nn.Conv2d(
            64, 64, kernel_size=3, stride=2, padding=1
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, images):
        x = swish(self.conv1(images))
        x = swish(self.conv2(x))
        x = swish(self.conv3(x))
        x = swish(self.conv4(x))
        x = self.flatten(x)
        x = swish(self.fc1(x))
        return self.fc2(x)


def langevin_sample(
    model,
    initial_images,
    steps=60,
    step_size=10.0,
    noise_std=0.005,
    generator=None,
):
    """Update image pixels through Langevin sampling."""
    images = initial_images.detach().clone()

    for _ in range(steps):
        # Add noise without recording the update in the graph.
        with torch.no_grad():
            noise = torch.randn(
                images.shape,
                device=images.device,
                dtype=images.dtype,
                generator=generator,
            )
            images = (images + noise_std * noise).clamp(-1.0, 1.0)

        # Compute gradients with respect to the image pixels.
        with torch.enable_grad():
            images.requires_grad_(True)
            energy = model(images)
            gradients, = torch.autograd.grad(energy.sum(), images)

        # Move the pixels toward lower energy.
        with torch.no_grad():
            gradients = gradients.clamp(-0.03, 0.03)
            images = (images - step_size * gradients).clamp(-1.0, 1.0)

    return images.detach()
