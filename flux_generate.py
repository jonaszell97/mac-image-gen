#!/usr/bin/env python3
"""
flux_generate.py — Generate images using the FLUX.2 Klein pipeline.

Usage:
    python flux_generate.py "a beautiful sunset" --count 4 --resolution 512x512
"""

import argparse
import os
import random
import re
from pathlib import Path
from typing import Any
from PIL import Image

def parse_resolution(value: str) -> tuple[int, int]:
    """Parse a resolution string like '512x512' or '1024x768'."""
    match = re.fullmatch(r"(\d+)[x×](\d+)", value.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(
            f"Invalid resolution '{value}'. Expected format: WIDTHxHEIGHT (e.g. 512x512)"
        )
    return int(match.group(1)), int(match.group(2))


def prompt_to_filename(prompt: str) -> str:
    """Derive a safe filename stem from a prompt string."""
    slug = re.sub(r"[^\w\s-]", "", prompt.lower())
    slug = re.sub(r"[\s_-]+", "_", slug).strip("_")
    return slug[:60] or "output"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate images with the FLUX.2 Klein diffusion pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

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
        help="Base random seed. Each image uses seed+i. Defaults to a random seed.",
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
            "If a directory (or ends with /), images are saved as <dir>/<prompt_slug>_<i>.png. "
            "Otherwise used as a filename prefix: <prefix>_<i>.png. "
            "Defaults to a directory named after the prompt."
        ),
    )
    parser.add_argument(
        "--high-watermark",
        type=float,
        default=None,
        metavar="RATIO",
        help=(
            "Set PYTORCH_MPS_HIGH_WATERMARK_RATIO. "
            "Use 0.0 to disable the MPS memory limit (risky; increases system pressure)."
        ),
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="black-forest-labs/FLUX.2-klein-4B",
        metavar="PATH_OR_ID",
        help="Local path or Hugging Face repo ID for the FLUX.2 Klein model.",
    )

    return parser.parse_args()


def resolve_output_prefix(output_arg: str | None, prompt: str) -> tuple[str, str]:
    """
    Return (directory, filename_prefix) derived from --output and the prompt.

    Examples
    --------
    --output not set          → ("prompt_slug/", "prompt_slug")
    --output out/             → ("out/",          "prompt_slug")
    --output out/my_image     → ("out/",          "my_image")
    """
    slug = prompt_to_filename(prompt)

    if output_arg is None:
        return slug, slug

    if output_arg.endswith("/") or output_arg.endswith(os.sep):
        return output_arg, slug

    parent = str(Path(output_arg).parent)
    stem = Path(output_arg).name
    return parent, stem


def main() -> None:
    args = parse_args()

    # Apply MPS high-watermark override before importing torch
    if args.high_watermark is not None:
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(args.high_watermark)

    import torch
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

    # Resolve output paths
    out_dir, file_prefix = resolve_output_prefix(args.output, args.prompt)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # Resolve seed
    base_seed = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)
    print(f"Base seed: {base_seed}")

    # Device / dtype setup
    device = "mps"
    dtype = torch.float16
    torch.set_float32_matmul_precision("high")

    width, height = args.resolution

    print(f"Loading model from: {args.model_path}")
    pipe = Flux2KleinPipeline.from_pretrained(args.model_path, torch_dtype=dtype) # pyright: ignore[reportUnknownMemberType]
    pipe = pipe.to(device) # pyright: ignore[reportUnknownMemberType]

    if args.attention_slicing:
        print("Attention slicing enabled.")
        pipe.enable_attention_slicing()

    print(
        f"Generating {args.count} image(s) | "
        f"{width}x{height} | "
        f"guidance={args.guidance} | steps={args.steps}"
    )

    with torch.inference_mode():
        for i in range(args.count):
            seed = base_seed + i
            gen = torch.Generator(device="cpu").manual_seed(seed)

            result: Any = pipe( # pyright: ignore[reportUnknownVariableType]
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


if __name__ == "__main__":
    main()