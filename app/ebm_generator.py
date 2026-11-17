"""Generate CIFAR-10-style images with the trained energy model."""

from io import BytesIO
from pathlib import Path

import torch
from torchvision.utils import save_image

from app.ebm_model import EnergyModel, langevin_sample


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "cifar10_ebm.pt"
)


class EBMImageGenerator:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                "EBM weights are missing. Run train_ebm.py first."
            )

        checkpoint = torch.load(
            model_path, map_location="cpu", weights_only=True
        )

        self.model = EnergyModel().cpu()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.model.requires_grad_(False)

        self.epoch = int(checkpoint["epoch"])
        self.step_size = float(checkpoint["config"]["step_size"])
        self.noise_std = float(checkpoint["config"]["noise_std"])

    def generate(
        self,
        num_images: int = 4,
        seed: int | None = None,
        steps: int = 256,
    ) -> bytes:
        if not 1 <= num_images <= 16:
            raise ValueError("num_images must be between 1 and 16.")
        if not 1 <= steps <= 512:
            raise ValueError("steps must be between 1 and 512.")
        if seed is not None and not 0 <= seed <= 4294967295:
            raise ValueError("seed must be between 0 and 4294967295.")

        # Keep each request's random state independent.
        rng = torch.Generator(device="cpu")
        if seed is None:
            rng.seed()
        else:
            rng.manual_seed(seed)

        initial_images = (
            torch.rand(
                (num_images, 3, 32, 32),
                generator=rng,
                device="cpu",
            ) * 2.0 - 1.0
        )

        # The sampler computes gradients with respect to images.
        images = langevin_sample(
            self.model,
            initial_images,
            steps=steps,
            step_size=self.step_size,
            noise_std=self.noise_std,
            generator=rng,
        )

        if not torch.isfinite(images).all().item():
            raise RuntimeError("EBM sampling produced non-finite values.")

        images = ((images + 1.0) / 2.0).clamp(0.0, 1.0)

        output = BytesIO()
        save_image(
            images, output, nrow=min(4, num_images), format="PNG"
        )
        return output.getvalue()
