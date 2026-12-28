"""Produce a local Hugging Face model from a verified LocalMotion export."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from localmotion_client._records import plain
from localmotion_client.weights import WeightsHandle

from .checkpoint.logical_weights import logical_weights
from .training.components.packages import load_registry


def export_huggingface(
    weights: str | Path | WeightsHandle,
    destination: str | Path,
    *,
    base_checkpoint: str | Path | None = None,
    max_shard_bytes: int = 5 << 30,
    merge_lora: bool = True,
    workload_packages: Sequence[str] = ("localmotion-workloads",),
) -> Path:
    """Export model weights to a new Hugging Face directory on CPU.

    Parameters
    ----------
    weights : str, path or WeightsHandle
        Downloaded weights directory or the result of a weights export.
    destination : str or path
        New local directory. A handle needs space for a temporary download.
    base_checkpoint : str or path, optional
        Local Hugging Face directory for tokenizer files and omitted weights.
        For an omitted pretrained base, the built-in decoder exporter defaults
        to the recorded local directory or the exact revision in the Hub cache.
        It never downloads a base checkpoint.
    max_shard_bytes : int, optional
        Target shard size. A single larger tensor occupies its own shard.
    merge_lora : bool, optional
        Merge adapters into the model by default. False writes a standalone
        PEFT adapter for supported dense projections.
    workload_packages : sequence of str, optional
        Installed packages providing trusted conversion hooks.

    Returns
    -------
    pathlib.Path
        Local directory containing model configuration and safetensors
        weights, or a PEFT adapter when ``merge_lora=False``.
    """
    if type(max_shard_bytes) is not int or max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be a positive integer")
    if type(merge_lora) is not bool:
        raise TypeError("merge_lora must be a boolean")
    output = Path(destination)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    base = Path(base_checkpoint) if base_checkpoint is not None else None
    if base is not None and not base.is_dir():
        raise NotADirectoryError(base)
    with TemporaryDirectory(
        dir=output.parent, prefix=".localmotion-export-"
    ) as temporary:
        root = Path(temporary)
        source = (
            weights.download(root / "weights").result()
            if isinstance(weights, WeightsHandle)
            else Path(weights)
        )
        stage = root / "model"
        stage.mkdir()
        with logical_weights(source) as (config, manifest, tensors):
            model = config.model
            if not model.name:
                raise ValueError("weights require an installed model")
            resolved = load_registry(workload_packages).resolve_model(
                model.name, settings=model, logical=True
            )
            hook = resolved.component.export_huggingface
            if hook is None:
                raise ValueError(f"{model.name} has no Hugging Face exporter")
            settings = resolved.component.config(**plain(resolved.config))
            hook(
                settings,
                tensors,
                stage,
                base,
                max_shard_bytes,
                manifest.info.frozen_base,
                merge_lora,
            )
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--max-shard-bytes", type=int, default=5 << 30)
    parser.add_argument("--adapter-only", action="store_false", dest="merge_lora")
    args = parser.parse_args()
    print(
        export_huggingface(
            args.weights,
            args.destination,
            base_checkpoint=args.base_checkpoint,
            max_shard_bytes=args.max_shard_bytes,
            merge_lora=args.merge_lora,
        )
    )


if __name__ == "__main__":
    main()
