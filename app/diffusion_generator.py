"""Generate CIFAR-10-style images with the trained diffusion model."""

from io import BytesIO
from pathlib import Path

import torch
from torchvision.utils import save_image

from app.diffusion_model import DiffusionUNet, sample_diffusion


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "cifar10_diffusion.pt"
)


class DiffusionImageGenerator:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                "Diffusion weights are missing. Run train_diffusion.py first."
            )

        checkpoint = torch.load(
            model_path, map_location="cpu", weights_only=True
        )

        self.model = DiffusionUNet().cpu()
        self.model.load_state_dict(checkpoint["ema_model_state_dict"])
        self.model.eval()
        self.model.requires_grad_(False)

        self.epoch = int(checkpoint["epoch"])
        self.mean = torch.tensor(
            checkpoint["normalizer_mean"], dtype=torch.float32
        ).reshape(1, 3, 1, 1)
        self.std = torch.tensor(
            checkpoint["normalizer_std"], dtype=torch.float32
        ).reshape(1, 3, 1, 1)

    @torch.no_grad()
    def generate(
        self,
        num_images: int = 4,
        seed: int | None = None,
        steps: int = 100,
    ) -> bytes:
        if not 1 <= num_images <= 16:
            raise ValueError("num_images must be between 1 and 16.")
        if not 1 <= steps <= 200:
            raise ValueError("steps must be between 1 and 200.")
        if seed is not None and not 0 <= seed <= 4294967295:
            raise ValueError("seed must be between 0 and 4294967295.")

        rng = torch.Generator(device="cpu")
        if seed is None:
            rng.seed()
        else:
            rng.manual_seed(seed)

        initial_noise = torch.randn(
            (num_images, 3, 32, 32),
            generator=rng,
            device="cpu",
        )

        images = sample_diffusion(
            self.model, initial_noise, steps=steps
        )

        if not torch.isfinite(images).all().item():
            raise RuntimeError("Diffusion sampling produced non-finite values.")

        # Undo the normalization used during training.
        images = (images * self.std + self.mean).clamp(0.0, 1.0)

        output = BytesIO()
        save_image(
            images, output, nrow=min(4, num_images), format="PNG"
        )
        return output.getvalue()
