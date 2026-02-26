"""Abstract base class for image generation models.

Adding a new model
------------------
1. Create ``src/mac_image_gen/models/<your_model>.py``.
2. Subclass :class:`BaseImageGenerator` and implement all abstract methods.
3. Register a subcommand in :mod:`mac_image_gen.cli` by calling
   ``subparsers.add_parser(...)`` and ``parser.set_defaults(model_cls=YourModel)``.

That's it — the CLI dispatcher in :func:`mac_image_gen.cli.main` will call
``YourModel.generate(args)`` automatically.
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod


class BaseImageGenerator(ABC):
    """Contract that every image generation back-end must satisfy.

    Each concrete subclass represents one model family (e.g. FLUX.2 Klein,
    Stable Diffusion, etc.). The class-level interface intentionally has no
    shared state so that generators remain stateless helpers rather than
    long-lived objects.
    """

    # ------------------------------------------------------------------
    # Subclass API
    # ------------------------------------------------------------------

    @classmethod
    @abstractmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Populate *parser* with model-specific CLI arguments.

        Called once during CLI setup. Add every flag or positional argument
        that :meth:`generate` expects via the ``args`` namespace.

        Parameters
        ----------
        parser:
            The subcommand :class:`~argparse.ArgumentParser` dedicated to
            this model. Common arguments (``--output``, ``--count``, etc.)
            should be added here if the model supports them.
        """

    @classmethod
    @abstractmethod
    def generate(cls, args: argparse.Namespace) -> None:
        """Run image generation and save results to disk.

        Heavy imports (``torch``, ``diffusers``, …) should happen *inside*
        this method, not at module level, so that importing the model class
        does not force PyTorch to load until the user actually invokes it.

        Parameters
        ----------
        args:
            Parsed arguments from the subcommand parser populated by
            :meth:`add_arguments`.
        """
