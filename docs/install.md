# Installation

Choose the installation that matches what you need on this machine:

| Install | Platform | What you need |
| --- | --- | --- |
| **Compute node & service** *(includes client & planner)* | Linux with NVIDIA GPU(s) | NVIDIA driver, CUDA toolkit (`nvcc`), Python 3.12 (installed by setup if absent) |
| **Client only** | Linux or macOS | Python 3.12+ and NumPy only — no GPU or PyTorch required |
| **CPU-only service / offline planner** | Linux or macOS | Python 3.12+, C/C++ compiler, and CMake 3.25+ — no GPU or PyTorch required |

If you run the client, coordinating service, or offline planner on the compute node itself, the compute-node installation already includes all three. Native Windows is not supported (on Windows, use WSL2).

## Clone the repository

```bash
git clone https://github.com/als244/localmotion.git
cd localmotion
```

## Compute node & service

`./scripts/setup.sh` sets up a complete compute-node environment: it creates `.venv` with Python 3.12 (via `uv`), installs PyTorch 2.13 for your GPU, compiles and installs the `localmotion` engine (`Server` and `NodeDaemon`), `localmotion-client`, and `localmotion-workloads` packages, installs the pinned `mlops` kernel library, and verifies the CUDA backend and PyTorch storage adapter.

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

## Client only (no GPU)

To connect to a LocalMotion service from another Linux or macOS machine (or a minimal environment without PyTorch), install only `localmotion-client` (which depends only on NumPy):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./packages/client
```

## CPU-only offline planner (no GPU)

To inspect saved `.lm` artifacts, render HTML reports, or run offline memory/bandwidth sweeps on Linux or macOS without PyTorch or a GPU:

```bash
python -m pip install ./packages/client ./packages/engine \
    --config-setting cmake.define.LOCALMOTION_CPU_ONLY=ON
```

## Next steps

- Run [Build, profile, plan and execute](python/phases.md) with your own workload
  or follow the [four-phase Qwen pretraining example](examples/qwen-pretraining.md).
- Start the service and run the [Quickstart](python/client-quickstart.md#start-the-service).
- Prepare datasets and try the [training examples](examples/client-training.md) or [standalone demos](../examples/demos/README.md).
- For contributor CMake builds, CTest canaries, `pytest`, `ruff`, `mypy`, and Sphinx checks, see [Repository structure and validation](development/repository.md#validation).
