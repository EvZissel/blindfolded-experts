# Modified interactive Procgen to support Blindfolded Play

This folder provides a modified version of the OpenAI `procgen` package with changes to `tools.py` and `interactive.py` to enable interactive play and support "blindfolded" experiments.

## Overview

Use this repository to build and run the modified `procgen` package from source. The recommended workflow is to clone the official `procgen` repository, replace the original files with the modified ones here, and install in editable mode for development and experimentation.

## Requirements

- Python (use the version in `environment.yml`)
- Conda (recommended) or an equivalent environment manager
- pip
- On Windows: Visual Studio 16 2019 is required for building native extensions

## Install from source (recommended)

1. Clone the official `procgen` repo and enter the directory:
```bash
git clone git@github.com:openai/procgen.git
cd procgen
conda env update --name procgen --file environment.yml
conda activate procgen
```
2. Replace the original `tools.py` and `interactive.py` files with the modified versions from this folder.
* Copy interactive_procgen/tools.py -> procgen/tools.py
* Copy interactive_procgen/interactive.py -> procgen/interactive.py
3. Install `procgen` in editable mode:
```bash
pip install -e .
# expected output includes: "building procgen...done"
```
4. lunch interactive play:
```bash
python -m procgen.interactive --env_name <ENV_NAME>
# e.g.: python -m procgen.interactive --env_name maze
``` 