"""Assignment 4 image-generation endpoints."""

from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from app.diffusion_generator import DiffusionImageGenerator
from app.ebm_generator import EBMImageGenerator


router = APIRouter(
    prefix="/generate-image",
    tags=["Assignment 4"],
)

PNG_RESPONSES = {
    200: {
        "description": "A PNG grid of generated 32x32 RGB images.",
        "content": {"image/png": {}},
    },
    503: {
        "description": "The required model weights are missing.",
    },
}


@lru_cache(maxsize=1)
def get_ebm_generator() -> EBMImageGenerator:
    return EBMImageGenerator()


@lru_cache(maxsize=1)
def get_diffusion_generator() -> DiffusionImageGenerator:
    return DiffusionImageGenerator()


@router.get(
    "/ebm",
    response_class=Response,
    responses=PNG_RESPONSES,
)
def generate_ebm_image(
    num_images: int = Query(default=4, ge=1, le=16),
    steps: int = Query(default=256, ge=1, le=512),
    seed: int | None = Query(default=None, ge=0, le=4294967295),
) -> Response:
    """Generate images using the CIFAR-10-trained energy model."""
    try:
        image_bytes = get_ebm_generator().generate(
            num_images=num_images,
            seed=seed,
            steps=steps,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return Response(
        content=image_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@router.get(
    "/diffusion",
    response_class=Response,
    responses=PNG_RESPONSES,
)
def generate_diffusion_image(
    num_images: int = Query(default=4, ge=1, le=16),
    steps: int = Query(default=100, ge=1, le=200),
    seed: int | None = Query(default=None, ge=0, le=4294967295),
) -> Response:
    """Generate images using the CIFAR-10-trained diffusion model."""
    try:
        image_bytes = get_diffusion_generator().generate(
            num_images=num_images,
            seed=seed,
            steps=steps,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return Response(
        content=image_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )
