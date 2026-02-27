"""Z-Image Turbo image generation back-end.

This module wraps the ``Tongyi-MAI/Z-Image-Turbo`` diffusion model
using the Hugging Face *diffusers* ``ZImagePipeline``.

Typical usage via the CLI
-------------------------
.. code-block:: bash

    mac-image-gen z-image-turbo "a misty mountain at dawn" \\
        --count 4 --resolution 1024x1024 --steps 8 --seed 42
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from mac_image_gen.models.base import BaseImageGenerator
from mac_image_gen.utils import parse_resolution, resolve_output_prefix

#: Default Hugging Face repo ID for the Z-Image Turbo model.
DEFAULT_MODEL = "Tongyi-MAI/Z-Image-Turbo"

#: Default negative prompt recommended for Z-Image Turbo.
DEFAULT_NEGATIVE_PROMPT = (
    "Text, close-up, cropping, out of frame, worst quality, low quality, JPEG artifacts, PGLY, duplicate, pathological"
    "Missing, extra fingers, mutated hands, poorly drawn hands, poorly drawn faces, mutations, deformities, blurriness, dehydration, poor anatomy"
    "Disastrous proportions, superfluous limbs, cloned face, disfigurement, grotesque proportions, deformed limbs, missing arms, missing legs"
    "Extra arms, extra legs, fused fingers, too many fingers, long neck"
)


class ZImageTurboGenerator(BaseImageGenerator):
    """Image generator backed by the Z-Image Turbo diffusion model.

    The model runs on the Apple MPS device (``mps``) and uses ``float32``
    precision (``bfloat16`` is only available on CUDA). Guidance scale is
    fixed at 0.0 as required by the Turbo variant.
    """

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Register all Z-Image Turbo-specific CLI arguments onto *parser*."""
        parser.add_argument(
            "prompt",
            type=str,
            help="Text prompt describing the image(s) to generate.",
        )
        parser.add_argument(
            "--negative-prompt",
            type=str,
            default=None,
            metavar="TEXT",
            help=(
                "Negative prompt to guide generation away from unwanted content. "
                "Defaults to a built-in quality/anatomy filter."
            ),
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
            default="1024x1024",
            metavar="WxH",
            help="Output resolution as WIDTHxHEIGHT (e.g. 1024x1024, 1280x720).",
        )
        parser.add_argument(
            "--steps",
            type=int,
            default=4,
            metavar="N",
            help="Number of DiT denoising steps (the pipeline uses steps+1 forwards internally).",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            metavar="INT",
            help="Base random seed. Image *i* uses seed+i. Defaults to a random seed.",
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
            "--flash-attention",
            action="store_true",
            default=False,
            help="Use Flash Attention 2 backend if flash_attn is installed (CUDA only).",
        )
        parser.add_argument(
            "--compile",
            action="store_true",
            default=False,
            help=(
                "Compile the DiT transformer with torch.compile for faster inference "
                "(first run will be slower due to compilation)."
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
            help="Local path or Hugging Face repo ID for the Z-Image Turbo model.",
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
        from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
        from diffusers.pipelines.z_image.pipeline_output import ZImagePipelineOutput
        from PIL import Image  # noqa: F401 — ensure Pillow is available early

        # --- Output paths ------------------------------------------------
        out_dir, file_prefix = resolve_output_prefix(args.output, args.prompt)
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        # --- Seed --------------------------------------------------------
        base_seed: int = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)
        print(f"Base seed: {base_seed}")

        # --- Device / dtype ---------------------------------------------
        # bfloat16 is only supported on CUDA; use float32 on MPS/CPU.
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float32
        torch.set_float32_matmul_precision("high")

        width, height = args.resolution
        negative_prompt = args.negative_prompt or DEFAULT_NEGATIVE_PROMPT

        # --- Load model -------------------------------------------------
        print(f"Loading model from: {args.model_path}")
        pipe = ZImagePipeline.from_pretrained(
            args.model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        pipe.to(device)
        
        # [Optional] Flash Attention — only meaningful on CUDA.
        if args.flash_attention:
            try:
                import flash_attn  # type: ignore  # noqa: F401
                pipe.transformer.set_attention_backend("flash")
                print("Flash Attention 2 enabled.")
            except Exception as exc:
                print(f"Flash Attention not available, skipping: {exc}")

        # [Optional] torch.compile for faster repeated inference.
        if args.compile:
            print("Compiling transformer (first run will be slower) …")
            pipe.transformer.compile()

        print(
            f"Generating {args.count} image(s) | "
            f"{width}x{height} | "
            f"steps={args.steps}"
        )

        # --- Generation loop --------------------------------------------
        with torch.inference_mode():
            for i in range(args.count):
                seed = base_seed + i
                gen = torch.Generator(device=device).manual_seed(seed)

                # The pipeline internally performs `steps + 1` DiT forwards,
                # so we pass `args.steps + 1` to achieve the intended step count.
                result: Any = pipe(
                    prompt=args.prompt,
                    negative_prompt=negative_prompt,
                    height=height,
                    width=width,
                    num_inference_steps=args.steps + 1,
                    guidance_scale=0.0,  # Must be 0.0 for Turbo variants.
                    generator=gen,
                )

                assert isinstance(result, ZImagePipelineOutput)
                image: Image.Image = result.images[0]

                out_path = os.path.join(out_dir, f"{file_prefix}_{i:04d}.png")
                image.save(out_path)
                print(f"  [{i + 1}/{args.count}] seed={seed} → {out_path}")

        print("Done.")
