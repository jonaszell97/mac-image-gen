"""Shared utilities used across image generation models."""

import argparse
import os
import re
from pathlib import Path


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse a resolution string such as ``'512x512'`` or ``'1024x768'``.

    Parameters
    ----------
    value:
        Resolution string in ``WIDTHxHEIGHT`` format (``x`` or ``×`` separator).

    Returns
    -------
    tuple[int, int]
        ``(width, height)`` as integers.

    Raises
    ------
    argparse.ArgumentTypeError
        If *value* does not match the expected format.
    """
    match = re.fullmatch(r"(\d+)[x×](\d+)", value.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(
            f"Invalid resolution '{value}'. Expected format: WIDTHxHEIGHT (e.g. 512x512)"
        )
    return int(match.group(1)), int(match.group(2))


def prompt_to_filename(prompt: str) -> str:
    """Derive a filesystem-safe filename stem from a prompt string.

    The prompt is lower-cased, stripped of non-word characters, and truncated
    to 60 characters so the result is usable as a directory or file name.

    Parameters
    ----------
    prompt:
        The text prompt to convert.

    Returns
    -------
    str
        A slug string suitable for use in a file name.
    """
    slug = re.sub(r"[^\w\s-]", "", prompt.lower())
    slug = re.sub(r"[\s_-]+", "_", slug).strip("_")
    return slug[:60] or "output"


def resolve_output_prefix(output_arg: str | None, prompt: str) -> tuple[str, str]:
    """Resolve the output directory and filename prefix from CLI arguments.

    Parameters
    ----------
    output_arg:
        Value of the ``--output`` CLI argument, or ``None`` if not provided.
    prompt:
        The generation prompt (used to derive a default name).

    Returns
    -------
    tuple[str, str]
        ``(directory, filename_prefix)``

    Examples
    --------
    - ``--output`` not set  → ``("prompt_slug/", "prompt_slug")``
    - ``--output out/``     → ``("out/",          "prompt_slug")``
    - ``--output out/img``  → ``("out/",          "img")``
    """
    slug = prompt_to_filename(prompt)

    if output_arg is None:
        return slug, slug

    if output_arg.endswith("/") or output_arg.endswith(os.sep):
        return output_arg, slug

    parent = str(Path(output_arg).parent)
    stem = Path(output_arg).name
    return parent, stem
