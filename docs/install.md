# Installation

Choose the installation that matches what this machine will do:

| Role | Where it runs | What you need |
| --- | --- | --- |
| **GPU training server** | Linux host with NVIDIA GPU(s) | NVIDIA driver, CUDA toolkit (`nvcc`), Python 3.12 (installed by setup if absent) |
| **Lightweight client** | Laptop or login node (Linux/macOS) | Python 3.12+ and NumPy only — no GPU or PyTorch required |
| **CPU-only offline planner** | Laptop or CPU host | Python 3.12+ and C/C++ compiler + CMake 3.25+ |

The GPU server installation already includes the client package.

## Clone the repository

```bash
git clone https://github.com/als244/localmotion.git
cd localmotion
```

## GPU training server

`./scripts/setup.sh` sets up a complete server environment: it creates `.venv` with Python 3.12 (via `uv`), installs PyTorch 2.13 for your GPU, compiles and installs the `localmotion` engine, `localmotion-client`, and `localmotion-workloads` packages, installs the pinned `mlops` kernel library, and verifies the CUDA backend and PyTorch storage adapter.

```bash
./scripts/setup.sh
source .venv/bin/activate
```

### Prerequisites

- **Linux** with an **NVIDIA GPU** and driver installed.
- **CUDA toolkit compiler (`nvcc`)** matching PyTorch's CUDA major version. PyTorch wheels ship the CUDA runtime but not `nvcc`. If `nvcc` is not on `PATH` or in `/usr/local/cuda*`, either install the system CUDA toolkit, install it into Conda (`conda install -c nvidia cuda-nvcc`), or set `CUDACXX=/path/to/nvcc` before running setup.

### Existing Conda or virtual environment

Pass `--python` to install into an existing Python 3.12 environment instead of creating `.venv`:

```bash
./scripts/setup.sh --python "$CONDA_PREFIX/bin/python"
```

### Optional expert-parallel kernels

For expert-parallel MoE workloads, install the optional `mlops` expert-parallel providers:

```bash
./scripts/setup.sh --expert-parallel quack   # or: te | both
```

> **Note on `mlops`:** If a sibling checkout exists at `../mlops`, setup installs from it directly (warning if it differs from the pinned revision); otherwise setup clones the pinned revision into `${XDG_CACHE_HOME:-$HOME/.cache}/localmotion/sources/`.

## Lightweight client (no GPU)

On a separate laptop or login host, only `localmotion-client` (which depends only on NumPy) is needed:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./packages/client
```

## CPU-only offline planner (no GPU)

To inspect saved `.lmp` artifacts, render HTML reports, or run offline memory/bandwidth sweeps without PyTorch or a GPU:

```bash
python -m pip install ./packages/client ./packages/engine \
    --config-setting cmake.define.LOCALMOTION_CPU_ONLY=ON
```

## Next steps

- Start the service and run the [Quickstart](../README.md#start-the-service).
- Prepare datasets and try the [training examples](examples/client-training.md) or [standalone demos](../examples/demos/README.md).
- For contributor CMake builds, CTest canaries, `pytest`, `ruff`, `mypy`, and Sphinx checks, see [Repository structure and validation](development/repository.md#validation).
