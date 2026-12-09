"""Stream the real checkpoint through the workload and upstream models in FP32."""

import argparse
import copy
import json
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import mlops
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from localmotion.training.components import load_registry
from localmotion_client import LoRA, Model
from localmotion_workloads.models.catalog import reader
from localmotion_workloads.models.decoder.packing import packed_metadata
from localmotion_workloads.models.decoder.rotary import RotaryEmbedding

from .compare import add_pairs, parameter, passes, statistics
from .decoder import PREFIX
from .reference import Trainer
from .weights import RankArchive, ShardedEmbedding


class WorkloadTrainer(Trainer):
    def __init__(self, directory, initial, *, device="cpu", dtype=torch.float32):
        super().__init__(directory, initial, "float32", device=device, dtype=dtype)
        precision = str(dtype).removeprefix("torch.") if dtype else "bfloat16"
        settings = Model(
            "qwen4moe",
            config={"preset": "35b-a3b"},
            precision={"compute_dtype": precision, "lora_dtype": precision},
            lora=LoRA(rank=16, alpha=16)
            if any("lora_" in k for k in self.masters[max(self.masters)])
            else None,
        )
        with torch.device("meta"):
            self.template = (
                load_registry(["localmotion-workloads"])
                .resolve_model(settings.name, settings=settings)
                .create()
            )
        self.reader = reader("qwen4moe")(directory)
        self.final = self.load_module(self.template.final_norm, "final_norm.", {})

    def load_module(self, module, prefix, params):
        state = {}
        for key, leaf in module.state_dict().items():
            if key in params:
                value = params[key]
            else:
                source = self.reader.sources(prefix + key, self.template.config)
                value = source.read(self.reader.reader)
            state[key] = value.to(device=self.device, dtype=leaf.dtype)
        module.load_state_dict(state, assign=True)
        return module

    def materialize(self, i, grads=False):
        block = copy.deepcopy(self.template.blocks[i])
        params = self.masters.get(i, {})
        if block.ple is not None:
            del block.ple.ple_embedding.ngram_embedding
        self.load_module(block, f"blocks.{i}.", params).requires_grad_(False)
        if block.ple is not None:
            lookup = block.ple.ple_embedding
            multipliers = lookup.layer_multipliers
            sizes, offsets = lookup.ngram_heads_vocab_sizes, lookup.ngram_heads_offsets
            eos = self.template.config.eos_token_id
            shards = ShardedEmbedding(
                self.checkpoint,
                f"{PREFIX}layers.{i}.ple.ple_embedding.ngram_embedding.",
            )

            def features(tokens, positions):
                ids = mlops.qwen4.ngram_indices(
                    tokens,
                    positions,
                    multipliers,
                    sizes,
                    offsets,
                    eos,
                )
                return shards(ids).to(device=ids.device).flatten(-2)

            lookup.forward = features
        leaves = {k: block.get_parameter(k).requires_grad_(grads) for k in params}

        def invoke(x, **kwargs):
            return block(x, **kwargs)[0]

        return invoke, leaves

    def block_inputs(self, x, ids):
        n = ids.numel()
        lengths = ids.new_tensor([n, 0], dtype=torch.int32)
        config = self.template.config
        cumulative, chunks = mlops.prepare_packed_sequence_metadata(lengths, ids)
        return dict(
            tokens=ids,
            packing=packed_metadata(ids, lengths, capacity=n),
            rotary=RotaryEmbedding(
                config.rotary_width, base=config.rope_base, capacity=n
            ).to(self.device),
            cumulative=cumulative,
            chunks=chunks,
        )


def compare(models, opts, initial):
    kinds = ("gradient", "master_delta", "first_moment", "second_moment")
    totals = {key: [0.0] * 6 for key in kinds}
    records = {}
    for i, group in models[0].masters.items():
        for suffix in group:
            name = f"blocks.{i}.{suffix}"
            start = parameter(initial, name).flatten()
            a, b = (m.masters[i][suffix] for m in models)
            if a.grad is None or b.grad is None:
                if a.grad is not b.grad:
                    raise ValueError(f"gradient availability differs for {name}")
                if not suffix.startswith("mixer.indexer."):
                    raise ValueError(
                        f"both implementations omitted the gradient for {name}"
                    )
                continue
            own, other = (o.state[p] for o, p in zip(opts, (a, b), strict=True))
            stats = {k: [0.0] * 6 for k in kinds}
            for key, left, right in (
                ("gradient", a.grad, b.grad),
                ("master_delta", a, b),
                ("first_moment", own["exp_avg"], other["exp_avg"]),
                ("second_moment", own["exp_avg_sq"], other["exp_avg_sq"]),
            ):
                x, y = left.flatten(), right.flatten()
                for offset in range(0, x.numel(), 1 << 20):
                    s = slice(offset, offset + (1 << 20))
                    xx, yy = (
                        v[s] - start[s] if key == "master_delta" else v[s]
                        for v in (x, y)
                    )
                    add_pairs(stats[key], xx, yy)
                totals[key] = [
                    a + b for a, b in zip(stats[key], totals[key], strict=True)
                ]
            records[name] = {key: statistics(t) for key, t in stats.items()}
    return records, {
        key: {
            **statistics(values),
            "failed_tensors": sum(not passes(r[key], key) for r in records.values()),
            "tensors": len(records),
        }
        for key, values in totals.items()
    }


def run(args):
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    initial = RankArchive(args.initial)
    ids = torch.load(args.tokens, weights_only=True)[: args.length + 1]
    if ids.numel() != args.length + 1:
        raise ValueError("insufficient token IDs")
    models = (
        Trainer(
            args.model, initial, args.router_dtype, device="cpu", dtype=torch.float32
        ),
        WorkloadTrainer(args.model, initial),
    )
    opts = [
        torch.optim.AdamW(
            [p for group in m.masters.values() for p in group.values()],
            lr=args.lr,
            eps=args.eps,
            weight_decay=0,
            foreach=False,
        )
        for m in models
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    report = []
    for step in range(1, args.updates + 2):
        begin = time.perf_counter()
        grads = step <= args.updates
        losses = [m.microbatch(ids, args.length, grads) for m in models]
        record = {
            "reference_loss": losses[0],
            "workload_loss": losses[1],
            "router_dtype": args.router_dtype,
        }
        if grads:
            for opt in opts:
                opt.step()
            tensors, record["comparison"] = compare(models, opts, initial)
            (args.output / f"tensors-{step}.json").write_text(
                json.dumps(tensors, indent=2)
            )
            for opt in opts:
                opt.zero_grad(set_to_none=True)
        record["seconds"] = time.perf_counter() - begin
        report.append(record)
        (args.output / "reference.json").write_text(json.dumps(report, indent=2))
        print("step", step, record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "initial", "tokens", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--router-dtype", choices=("float32", "upstream"), default="float32")
    with patch.object(
        hf, "select_topk_indices", partial(hf.select_topk_indices, deterministic=True)
    ):
        run(p.parse_args())
