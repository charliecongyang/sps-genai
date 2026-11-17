"""Train a CIFAR-10 energy model for Assignment 4."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from app.ebm_model import EnergyModel, langevin_sample


ROOT = Path(__file__).resolve().parent


class ReplayBuffer:
    """Reuse generated images, with about 5% fresh noise per batch."""

    def __init__(self, device, capacity=8192):
        self.device = device
        self.capacity = capacity
        initial = torch.rand(128, 3, 32, 32, device=device) * 2 - 1
        self.examples = list(initial.split(1))

    def sample(self, batch_size):
        old_images = torch.cat(
            random.choices(self.examples, k=batch_size), dim=0
        )
        fresh_images = torch.rand_like(old_images) * 2 - 1
        replace = torch.rand(
            batch_size, 1, 1, 1, device=self.device
        ) < 0.05
        return torch.where(replace, fresh_images, old_images)

    def update(self, images):
        new_examples = list(images.detach().split(1))
        self.examples = (
            new_examples + self.examples
        )[:self.capacity]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a new CIFAR-10 energy model."
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--step-size", type=float, default=10.0)
    parser.add_argument("--noise-std", type=float, default=0.005)
    parser.add_argument("--preview-steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-images", type=int, default=0,
        help="Use a subset for a quick check; 0 uses all training images.",
    )
    parser.add_argument(
        "--device", default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
    )
    parser.add_argument(
        "--model-dir", default=str(ROOT / "models")
    )
    parser.add_argument(
        "--sample-dir", default=str(ROOT / "examples" / "ebm")
    )
    args = parser.parse_args()

    if min(
        args.epochs, args.batch_size, args.steps, args.preview_steps
    ) < 1:
        parser.error("Epochs, batch size, and sampling steps must be positive.")
    if args.max_images < 0:
        parser.error("--max-images must be 0 or positive.")
    if args.lr <= 0 or args.step_size <= 0:
        parser.error("Learning rate and step size must be positive.")
    if args.alpha < 0 or args.noise_std < 0:
        parser.error("Alpha and noise standard deviation cannot be negative.")

    return args


def main():
    args = parse_args()
    random.seed(args.seed)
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

    model_dir = Path(args.model_dir)
    sample_dir = Path(args.sample_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        ),
    ])
    dataset = datasets.CIFAR10(
        root=str(ROOT / "data"),
        train=True,
        download=True,
        transform=transform,
    )

    if args.max_images:
        selection_rng = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(
            len(dataset), generator=selection_rng
        ).tolist()
        dataset = Subset(dataset, indices[:args.max_images])

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = EnergyModel().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, betas=(0.0, 0.999)
    )
    buffer = ReplayBuffer(device)

    # Keep the same initial images for previews across epochs.
    preview_rng = torch.Generator().manual_seed(args.seed + 1)
    preview_start = (
        torch.rand(32, 3, 32, 32, generator=preview_rng) * 2 - 1
    ).to(device)

    config = vars(args).copy()
    config.update({
        "dataset": "CIFAR-10",
        "training_images": len(dataset),
        "actual_device": str(device),
        "image_size": 32,
        "channels": 3,
    })
    history = []

    print(f"Using device: {device}", flush=True)
    print(f"Training images: {len(dataset)}", flush=True)
    print(f"Langevin steps per batch: {args.steps}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        totals = {
            "loss": 0.0,
            "contrastive_loss": 0.0,
            "regularization_loss": 0.0,
            "real_energy": 0.0,
            "fake_energy": 0.0,
        }
        seen = 0

        for batch_index, (real_images, _) in enumerate(loader, 1):
            real_images = real_images.to(device)
            batch_size = real_images.size(0)
            optimizer.zero_grad(set_to_none=True)

            # Add the small amount of noise used in the classroom example.
            real_images = (
                real_images
                + torch.randn_like(real_images) * args.noise_std
            ).clamp(-1.0, 1.0)

            # Sample negative images using input gradients.
            fake_images = langevin_sample(
                model,
                buffer.sample(batch_size),
                steps=args.steps,
                step_size=args.step_size,
                noise_std=args.noise_std,
            )
            buffer.update(fake_images)

            # Update model parameters using detached generated images.
            energies = model(
                torch.cat([real_images, fake_images], dim=0)
            )
            real_energy = energies[:batch_size]
            fake_energy = energies[batch_size:]

            contrastive_loss = (
                real_energy.mean() - fake_energy.mean()
            )
            regularization_loss = args.alpha * (
                real_energy.square().mean()
                + fake_energy.square().mean()
            )
            loss = contrastive_loss + regularization_loss

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss encountered.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=0.1,
                error_if_nonfinite=True,
            )
            optimizer.step()

            values = {
                "loss": loss.item(),
                "contrastive_loss": contrastive_loss.item(),
                "regularization_loss": regularization_loss.item(),
                "real_energy": real_energy.mean().item(),
                "fake_energy": fake_energy.mean().item(),
            }
            for name in totals:
                totals[name] += values[name] * batch_size
            seen += batch_size

            if (
                batch_index == 1
                or batch_index % 50 == 0
                or batch_index == len(loader)
            ):
                print(
                    f"Epoch {epoch}/{args.epochs} "
                    f"Batch {batch_index}/{len(loader)} "
                    f"Loss: {values['loss']:.4f} "
                    f"Real E: {values['real_energy']:.4f} "
                    f"Fake E: {values['fake_energy']:.4f}",
                    flush=True,
                )

        training_seconds = time.perf_counter() - started
        epoch_metrics = {
            "epoch": epoch,
            **{name: total / seen for name, total in totals.items()},
            "training_seconds": round(training_seconds, 2),
        }
        history.append(epoch_metrics)

        # Save CPU weights so the Docker API can load them on CPU.
        torch.save(
            {
                "model_state_dict": {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                },
                "epoch": epoch,
                "dataset": "CIFAR-10",
                "config": config,
            },
            model_dir / "cifar10_ebm.pt",
        )
        (model_dir / "cifar10_ebm_training.json").write_text(
            json.dumps(
                {"config": config, "history": history}, indent=2
            ) + "\n",
            encoding="utf-8",
        )

        model.eval()
        preview = langevin_sample(
            model,
            preview_start,
            steps=args.preview_steps,
            step_size=args.step_size,
            noise_std=args.noise_std,
        )
        if not torch.isfinite(preview).all().item():
            raise RuntimeError("Non-finite values in generated images.")

        preview_path = sample_dir / f"epoch_{epoch:03d}.png"
        save_image(
            preview.cpu(),
            preview_path,
            nrow=8,
            normalize=True,
            value_range=(-1, 1),
        )

        print(
            f"Epoch {epoch} saved. "
            f"Average loss: {epoch_metrics['loss']:.4f}. "
            f"Training time: {training_seconds:.1f} seconds.",
            flush=True,
        )
        print(f"Preview: {preview_path}", flush=True)

    print(
        f"Training complete. Weights: {model_dir / 'cifar10_ebm.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
