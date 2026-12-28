# Installation

The compute-node installation includes the training service, client and CPU planner.

<a id="prerequisites"></a>

| Install | Platform | Requirements |
| --- | --- | --- |
| [Compute node](#gpu-training) | Linux or WSL2 | NVIDIA GPU and driver, CUDA toolkit with `nvcc` |
| [Training client](#training-client) | Linux or macOS | Python 3.12+ (`pip` installs NumPy) |
| [CPU planner](#cpu-planner-and-service) | Linux or macOS | Python 3.12+, C/C++ toolchain, CMake 3.25+ |

## Clone the repository

```bash
git clone https://github.com/als244/localmotion.git
cd localmotion
```

<a id="compute-node-service"></a>

## GPU training

```bash
./scripts/setup.sh
source .venv/bin/activate
```

Setup creates a Python 3.12 environment with PyTorch 2.13, the LocalMotion
engine, client, workloads and MLOps kernels. It checks GPU access and the
PyTorch storage adapter.

### Existing Conda or virtual environment

Use `--python` to select the interpreter in an existing Python 3.12 environment.

```bash
./scripts/setup.sh --python "$CONDA_PREFIX/bin/python"
```

### Optional expert-parallel kernels

For expert-parallel MoE workloads, choose `quack`, `te` or `both` with
`--expert-parallel`.

```bash
./scripts/setup.sh --expert-parallel quack
```

<a id="client-only-no-gpu"></a>

## Training client

Install `localmotion-client` to connect to an existing training service.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./packages/client
```

<a id="cpu-only-offline-planner-no-gpu"></a>

## CPU planner and service

Install the CPU engine to plan from saved measurements, render reports or
host the training service.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./packages/client ./packages/engine \
    --config-setting cmake.define.LOCALMOTION_CPU_ONLY=ON
```

For catalog workloads such as Qwen, also run `python -m pip install ./packages/workloads`.
For a custom workload, install its component package.

## Check a native build

The local service, Build and Plan check the core library before doing work. Build and Measure workers also check their accelerator backend and PyTorch adapter. After an editable checkout changes native code, rerun `./scripts/setup.sh` with your original installation options. An ABI check detects interface mismatches. It cannot verify that the installed binary contains every source change.

## Next steps

- [Quickstart with Qwen3.5-0.8B](quickstart.md)
- [Qwen3-30B-A3B pretraining walkthrough](examples/qwen-pretraining.md)
- [LocalMotion Pipeline for custom workloads](python/phases.md)
- [Start a service and connect a training client](python/client.md#start-the-service)
- [Prepare training data](examples/client-training.md) and [run the demos](../examples/client/README.md)
- [Contributor setup and validation](development/repository.md#validation)
