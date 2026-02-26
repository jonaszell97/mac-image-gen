"""Command-line interface and subcommand dispatcher.

Usage
-----
.. code-block:: bash

    mac-image-gen <model> [options]
    python -m mac_image_gen <model> [options]

Models
------
``flux2-klein``
    FLUX.2 Klein 4B diffusion model (Apple Silicon / MPS).
``z-image-turbo``
    Z-Image Turbo diffusion model (Tongyi-MAI/Z-Image-Turbo, Apple Silicon / MPS).

Adding a new model
------------------
1. Implement :class:`~mac_image_gen.models.base.BaseImageGenerator` in a new
   module under ``src/mac_image_gen/models/``.
2. Import the class here and add a ``_register_<name>`` block (copy the
   ``flux2-klein`` block below as a template).
"""

from __future__ import annotations

import argparse
import sys

from mac_image_gen import __version__
from mac_image_gen.models.flux2_klein import Flux2KleinGenerator
from mac_image_gen.models.z_image_turbo import ZImageTurboGenerator


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mac-image-gen",
        description="Command-line image generation tools for Apple Silicon Macs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  mac-image-gen flux2-klein \"a misty mountain\" --count 4\n"
            "  mac-image-gen flux2-klein \"sunset over the sea\" --resolution 1024x768 --seed 1\n"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"mac-image-gen {__version__}",
    )

    subparsers = parser.add_subparsers(
        title="models",
        dest="model",
        metavar="<model>",
    )
    subparsers.required = True

    # ------------------------------------------------------------------
    # flux2-klein
    # ------------------------------------------------------------------
    flux2_klein_parser = subparsers.add_parser(
        "flux2-klein",
        help="Generate images with the FLUX.2 Klein 4B diffusion model.",
        description=(
            "Generate images using the FLUX.2 Klein 4B model "
            "(black-forest-labs/FLUX.2-klein-4B) on Apple Silicon via MPS."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    Flux2KleinGenerator.add_arguments(flux2_klein_parser)
    flux2_klein_parser.set_defaults(generator_cls=Flux2KleinGenerator)

    # ------------------------------------------------------------------
    # z-image-turbo
    # ------------------------------------------------------------------
    z_image_turbo_parser = subparsers.add_parser(
        "z-image-turbo",
        help="Generate images with the Z-Image Turbo diffusion model.",
        description=(
            "Generate images using the Z-Image Turbo model "
            "(Tongyi-MAI/Z-Image-Turbo) on Apple Silicon via MPS."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ZImageTurboGenerator.add_arguments(z_image_turbo_parser)
    z_image_turbo_parser.set_defaults(generator_cls=ZImageTurboGenerator)

    # ------------------------------------------------------------------
    # Register additional models here following the same pattern:
    #
    #   from mac_image_gen.models.my_model import MyModelGenerator
    #
    #   my_parser = subparsers.add_parser("my-model", help="...")
    #   MyModelGenerator.add_arguments(my_parser)
    #   my_parser.set_defaults(generator_cls=MyModelGenerator)
    # ------------------------------------------------------------------

    return parser


def main() -> None:
    """Entry point for the ``mac-image-gen`` console script."""
    parser = _build_parser()
    args = parser.parse_args()

    try:
        args.generator_cls.generate(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(1)
