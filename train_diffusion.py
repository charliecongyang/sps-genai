"""Train a CIFAR-10 diffusion model for Assignment 4."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from app.diffusion_model import (
    DiffusionUNet,
    diffusion_schedule,
    sample_diffusion,
)

ROOT = Path(__file__).resolve().parent


def channel_statistics(data, indices):
    """Calculate channel statistics using training images only."""
    total = np.zeros(3, dtype=np.float64)
    squares = np.zeros(3, dtype=np.float64)
    pixels = 0

    for start in range(0, len(indices), 512):
        batch = data[indices[start:start + 512]]
        batch = batch.astype(np.float64) / 255.0
        total += batch.sum(axis=(0, 1, 2))
        squares += (batch * batch).sum(axis=(0, 1, 2))
        pixels += batch.shape[0] * batch.shape[1] * batch.shape[2]

    mean = total / pixels
    std = np.sqrt(np.maximum(squares / pixels - mean**2, 1e-8))
    return mean.tolist(), std.tolist()


def cpu_copy(value):
    """Make checkpoint tensors portable across devices."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


@torch.no_grad()
def evaluate(model, loader, mean, std, device, seed):
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total_loss = 0.0
    count = 0

    for images, _ in loader:
        images = (images.to(device) - mean) / std
        batch_size = images.shape[0]

        # Reuse the same validation noise and times each epoch.
        noise = torch.randn(
            images.shape, generator=generator
        ).to(device)
        times = torch.rand(
            batch_size, 1, 1, 1, generator=generator
        ).to(device)

        noise_rates, signal_rates = diffusion_schedule(times)
        noisy_images = signal_rates * images + noise_rates * noise
        prediction = model(noisy_images, noise_rates.square())
        loss = F.mse_loss(prediction, noise)

        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite validation loss.")

        total_loss += loss.item() * batch_size
        count += batch_size

    return total_loss / count


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Total target epochs, including completed epochs when resuming.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--val-images", type=int, default=1000)
    parser.add_argument("--preview-steps", type=int, default=100)
    parser.add_argument(
        "--device", default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
    )
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    parser.add_argument(
        "--sample-dir",
        default=str(ROOT / "examples" / "diffusion"),
    )
    parser.add_argument(
        "--resume", default=None,
        help="Path to a saved diffusion checkpoint.",
    )
    args = parser.parse_args()

    if min(
        args.epochs, args.batch_size,
        args.val_images, args.preview_steps,
    ) < 1:
        parser.error("Epochs, batch size, validation size and steps must be positive.")
    if args.max_images < 0 or args.lr <= 0:
        parser.error("Invalid training size or learning rate.")

    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    dataset = datasets.CIFAR10(
        root=str(ROOT / "data"),
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    if args.val_images >= len(dataset):
        raise ValueError("Validation size must be smaller than the dataset.")

    split_generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(
        len(dataset), generator=split_generator
    ).tolist()

    val_indices = order[:args.val_images]
    train_indices = order[args.val_images:]
    if args.max_images:
        train_indices = train_indices[:args.max_images]

    resume = None
    if args.resume:
        resume = torch.load(
            args.resume, map_location="cpu", weights_only=True
        )
        for name in ("seed", "batch_size", "max_images", "val_images", "lr"):
            if getattr(args, name) != resume["config"][name]:
                flag = name.replace("_", "-")
                value = resume["config"][name]
                raise ValueError(f"Resume requires --{flag} {value}")

    if resume:
        mean_values = resume["normalizer_mean"]
        std_values = resume["normalizer_std"]
    else:
        mean_values, std_values = channel_statistics(
            dataset.data, train_indices
        )

    mean = torch.tensor(
        mean_values, dtype=torch.float32, device=device
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        std_values, dtype=torch.float32, device=device
    ).view(1, 3, 1, 1)

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = DiffusionUNet().to(device)
    ema_model = copy.deepcopy(model).eval()
    ema_model.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )

    start_epoch = 1
    global_step = 0
    history = []

    if resume:
        model.load_state_dict(resume["model_state_dict"])
        ema_model.load_state_dict(resume["ema_model_state_dict"])
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        start_epoch = resume["epoch"] + 1
        global_step = resume["global_step"]
        history = resume["history"]
        if start_epoch > args.epochs:
            raise ValueError("--epochs must exceed the saved epoch.")

    model_dir = Path(args.model_dir)
    sample_dir = Path(args.sample_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    preview_generator = torch.Generator().manual_seed(args.seed + 1)
    initial_noise = torch.randn(
        16, 3, 32, 32, generator=preview_generator
    ).to(device)

    config = {
        **vars(args),
        "dataset": "CIFAR-10",
        "training_images": len(train_indices),
        "validation_images": len(val_indices),
        "actual_device": str(device),
        "image_size": 32,
        "channels": 3,
        "ema_decay": 0.999,
        "ema_warmup": True,
        "weight_decay": 1e-4,
        "normalizer_mean": mean_values,
        "normalizer_std": std_values,
    }

    print(f"Using device: {device}", flush=True)
    print(f"Training images: {len(train_indices)}", flush=True)
    print(f"Validation images: {len(val_indices)}", flush=True)
    print("Channel mean:", [round(x, 4) for x in mean_values], flush=True)
    print("Channel std:", [round(x, 4) for x in std_values], flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        total_loss = 0.0
        seen = 0

        for batch_index, (images, _) in enumerate(train_loader, 1):
            images = (images.to(device) - mean) / std
            batch_size = images.shape[0]

            noise = torch.randn_like(images)
            times = torch.rand(
                batch_size, 1, 1, 1, device=device
            )
            noise_rates, signal_rates = diffusion_schedule(times)
            noisy_images = signal_rates * images + noise_rates * noise

            optimizer.zero_grad(set_to_none=True)
            prediction = model(noisy_images, noise_rates.square())
            loss = F.mse_loss(prediction, noise)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            global_step += 1

            # Use a shorter averaging window early in training.
            decay = min(0.999, (1 + global_step) / (10 + global_step))
            with torch.no_grad():
                for averaged, current in zip(
                    ema_model.parameters(), model.parameters()
                ):
                    averaged.mul_(decay).add_(current, alpha=1 - decay)
                for averaged, current in zip(
                    ema_model.buffers(), model.buffers()
                ):
                    averaged.copy_(current)

            loss_value = loss.item()
            total_loss += loss_value * batch_size
            seen += batch_size

            if (
                batch_index == 1
                or batch_index % 100 == 0
                or batch_index == len(train_loader)
            ):
                print(
                    f"Epoch {epoch}/{args.epochs} "
                    f"Batch {batch_index}/{len(train_loader)} "
                    f"Noise MSE: {loss_value:.4f}",
                    flush=True,
                )

        training_seconds = time.perf_counter() - started
        train_loss = total_loss / seen
        val_loss = evaluate(
            ema_model, val_loader, mean, std,
            device, args.seed + 1000,
        )

        history.append({
            "epoch": epoch,
            "train_noise_mse": train_loss,
            "val_noise_mse": val_loss,
            "training_seconds": round(training_seconds, 2),
        })

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "ema_model_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "normalizer_mean": mean_values,
            "normalizer_std": std_values,
            "config": config,
            "history": history,
        }
        temporary_path = model_dir / "cifar10_diffusion.tmp"
        torch.save(cpu_copy(checkpoint), temporary_path)
        temporary_path.replace(model_dir / "cifar10_diffusion.pt")

        (model_dir / "cifar10_diffusion_training.json").write_text(
            json.dumps(
                {"config": config, "history": history}, indent=2
            ) + "\n",
            encoding="utf-8",
        )

        generated = sample_diffusion(
            ema_model, initial_noise, steps=args.preview_steps
        )
        if not torch.isfinite(generated).all().item():
            raise RuntimeError("Non-finite values in generated images.")

        # Undo training normalization before saving the PNG.
        generated = (generated * std + mean).clamp(0.0, 1.0)
        preview_path = sample_dir / f"epoch_{epoch:03d}.png"
        save_image(generated.cpu(), preview_path, nrow=4)

        print(
            f"Epoch {epoch} saved. "
            f"Train MSE: {train_loss:.4f}, "
            f"Validation MSE: {val_loss:.4f}, "
            f"Training time: {training_seconds:.1f} seconds.",
            flush=True,
        )
        print(f"Preview: {preview_path}", flush=True)

    print(
        f"Training complete. Weights: "
        f"{model_dir / 'cifar10_diffusion.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
