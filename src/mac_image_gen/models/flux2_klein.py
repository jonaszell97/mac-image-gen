"""FLUX.2 Klein image generation back-end.

This module wraps the ``black-forest-labs/FLUX.2-klein-4B`` diffusion model
using the Hugging Face *diffusers* ``Flux2KleinPipeline``.

Typical usage via the CLI
-------------------------
.. code-block:: bash

    mac-image-gen flux2-klein "a misty mountain at dawn" \\
        --count 4 --resolution 1024x1024 --steps 4 --seed 42
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from mac_image_gen.models.base import BaseImageGenerator
from mac_image_gen.utils import parse_resolution, resolve_output_prefix

#: Default Hugging Face repo ID for the FLUX.2 Klein model.
DEFAULT_MODEL = "black-forest-labs/FLUX.2-klein-4B"


class Flux2KleinGenerator(BaseImageGenerator):
    """Image generator backed by the FLUX.2 Klein 4B diffusion model.

    The model runs on the Apple MPS device (``mps``) and uses ``float16``
    precision for a good balance of speed and memory usage on Apple Silicon.
    """

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Register all FLUX.2 Klein-specific CLI arguments onto *parser*."""
        parser.add_argument(
            "prompt",
            type=str,
            help="Text prompt describing the image(s) to generate.",
        )
        parser.add_argument(
            "--count",
            type=int,
            default=1,
            metavar="N",
            help="Number of images to generate.",
        )
        parser.add_argument(
            "--resolution",
            type=parse_resolution,
            default="512x512",
            metavar="WxH",
            help="Output resolution as WIDTHxHEIGHT (e.g. 512x512, 1024x768).",
        )
        parser.add_argument(
            "--attention-slicing",
            action="store_true",
            default=False,
            help="Enable attention slicing to reduce VRAM usage (may be slower).",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            metavar="INT",
            help="Base random seed. Image *i* uses seed+i. Defaults to a random seed.",
        )
        parser.add_argument(
            "--guidance",
            type=float,
            default=1.0,
            metavar="FLOAT",
            help="Classifier-free guidance scale.",
        )
        parser.add_argument(
            "--steps",
            type=int,
            default=4,
            metavar="N",
            help="Number of denoising inference steps.",
        )
        parser.add_argument(
            "--output",
            type=str,
            default=None,
            metavar="DIR_OR_PREFIX",
            help=(
                "Output path prefix or directory. "
                "If it ends with '/', images are saved as <dir>/<prompt_slug>_<i>.png. "
                "Otherwise used as a filename prefix: <prefix>_<i>.png. "
                "Defaults to a directory named after the prompt slug."
            ),
        )
        parser.add_argument(
            "--high-watermark",
            type=float,
            default=None,
            metavar="RATIO",
            help=(
                "Set PYTORCH_MPS_HIGH_WATERMARK_RATIO before loading torch. "
                "Use 0.0 to disable the MPS memory limit (increases system pressure)."
            ),
        )
        parser.add_argument(
            "--model-path",
            type=str,
            default=DEFAULT_MODEL,
            metavar="PATH_OR_ID",
            help="Local path or Hugging Face repo ID for the FLUX.2 Klein model.",
        )

    @classmethod
    def generate(cls, args: argparse.Namespace) -> None:
        """Load the pipeline and generate images according to *args*."""
        import os

        # Apply MPS high-watermark override *before* importing torch so the
        # environment variable is visible during torch initialisation.
        if args.high_watermark is not None:
            os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(args.high_watermark)

        import torch
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
        from PIL import Image  # noqa: F401 — ensure Pillow is available early

        # --- Output paths ------------------------------------------------
        out_dir, file_prefix = resolve_output_prefix(args.output, args.prompt)
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        # --- Seed --------------------------------------------------------
        base_seed: int = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)
        print(f"Base seed: {base_seed}")

        # --- Device / dtype ---------------------------------------------
        device = "mps"
        dtype = torch.float16
        torch.set_float32_matmul_precision("high")

        width, height = args.resolution

        # --- Load model -------------------------------------------------
        print(f"Loading model from: {args.model_path}")
        pipe: Any = Flux2KleinPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
        pipe = pipe.to(device)

        if args.attention_slicing:
            print("Attention slicing enabled.")
            pipe.enable_attention_slicing()

        print(
            f"Generating {args.count} image(s) | "
            f"{width}x{height} | "
            f"guidance={args.guidance} | steps={args.steps}"
        )

        # --- Generation loop --------------------------------------------
        with torch.inference_mode():
            for i in range(args.count):
                seed = base_seed + i
                gen = torch.Generator(device="cpu").manual_seed(seed)

                result: Any = pipe(
                    prompt=args.prompt,
                    height=height,
                    width=width,
                    guidance_scale=args.guidance,
                    num_inference_steps=args.steps,
                    generator=gen,
                )
                image: Image.Image = result.images[0]

                out_path = os.path.join(out_dir, f"{file_prefix}_{i:04d}.png")
                image.save(out_path)
                print(f"  [{i + 1}/{args.count}] seed={seed} → {out_path}")

        print("Done.")
