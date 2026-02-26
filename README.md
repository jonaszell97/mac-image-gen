# mac-image-gen

Command-line image generation tools for Apple Silicon Macs. Currently supports the **FLUX.2 Klein 4B** diffusion model via the MPS backend.

## Requirements

- macOS with Apple Silicon (M1 or later)
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

## Installation

```bash
# Clone the repository
git clone https://github.com/jonaszell/mac-image-gen
cd mac-image-gen

# Install the package and its dependencies with uv
uv sync

# Activate the virtual environment (or prefix commands with `uv run`)
source .venv/bin/activate
```

You can also install directly from the repo as an editable package:

```bash
uv pip install -e .
```

## Quick start

```bash
mac-image-gen flux2-klein "a misty mountain at dawn" --count 4 --resolution 1024x1024
```

Images are saved to a directory named after the prompt slug by default (e.g. `a_misty_mountain_at_dawn/`).

## Usage

```
mac-image-gen <model> [options]
```

### Models

#### `flux2-klein` — FLUX.2 Klein 4B

```
mac-image-gen flux2-klein PROMPT [options]
```

| Argument | Default | Description |
|---|---|---|
| `PROMPT` | *(required)* | Text prompt describing the image(s) to generate |
| `--count N` | `1` | Number of images to generate |
| `--resolution WxH` | `512x512` | Output resolution, e.g. `1024x768` |
| `--steps N` | `4` | Number of denoising inference steps |
| `--guidance FLOAT` | `1.0` | Classifier-free guidance scale |
| `--seed INT` | random | Base seed; image *i* uses `seed + i` |
| `--output DIR_OR_PREFIX` | prompt slug | Output directory or filename prefix |
| `--model-path PATH_OR_ID` | `black-forest-labs/FLUX.2-klein-4B` | Local path or Hugging Face repo ID |
| `--attention-slicing` | off | Enable attention slicing to reduce VRAM |
| `--high-watermark RATIO` | system default | Override `PYTORCH_MPS_HIGH_WATERMARK_RATIO` |

#### Examples

```bash
# Generate a single 512×512 image
mac-image-gen flux2-klein "a serene lake surrounded by pine trees"

# Generate 8 images at 1024×1024, reproducible with seed 100
mac-image-gen flux2-klein "a futuristic city skyline at night" \
    --count 8 --resolution 1024x1024 --seed 100

# Save to a specific directory
mac-image-gen flux2-klein "watercolour portrait of a fox" \
    --count 2 --output ~/Pictures/foxes/

# Use a locally downloaded model
mac-image-gen flux2-klein "abstract geometric shapes" \
    --model-path /models/flux2-klein
```

## Project layout

```
mac-image-gen/
├── pyproject.toml               # Project metadata and dependencies
├── .python-version              # Pin Python version for uv
├── README.md
└── src/
    └── mac_image_gen/
        ├── __init__.py          # Package version
        ├── __main__.py          # python -m mac_image_gen entry point
        ├── cli.py               # Subcommand dispatcher
        ├── utils.py             # Shared helpers (resolution parsing, slugs, …)
        └── models/
            ├── __init__.py
            ├── base.py          # BaseImageGenerator abstract class
            └── flux2_klein.py   # FLUX.2 Klein 4B implementation
```

## Adding a new model

1. Create `src/mac_image_gen/models/<your_model>.py` and subclass `BaseImageGenerator`:

```python
from mac_image_gen.models.base import BaseImageGenerator

class MyModelGenerator(BaseImageGenerator):
    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument("prompt", ...)
        # add more args ...

    @classmethod
    def generate(cls, args):
        import torch
        # load model and generate images ...
```

2. Register a subcommand in `src/mac_image_gen/cli.py` (follow the `flux2-klein` block as a template):

```python
from mac_image_gen.models.my_model import MyModelGenerator

my_parser = subparsers.add_parser("my-model", help="...")
MyModelGenerator.add_arguments(my_parser)
my_parser.set_defaults(generator_cls=MyModelGenerator)
```

The CLI dispatcher calls `generator_cls.generate(args)` automatically — no other changes are needed.

## Development

```bash
# Install with dev dependencies (pyright, ruff)
uv sync

# Type-check
uv run pyright

# Lint
uv run ruff check src

# Format
uv run ruff format src
```

## License

MIT
