"""Layer-streamed Qwen4 training using upstream Transformers and PyTorch."""

import argparse
import gc
import json
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from qualification.numerical.tolerances import (
    LOSS_ABSOLUTE_TOLERANCE,
    LOSS_RELATIVE_TOLERANCE,
)

from .decoder import PREFIX, layer
from .weights import Checkpoint, RankArchive


class Trainer:
    def __init__(
        self, directory, initial, router_dtype="upstream", *, device="cuda", dtype=None
    ):
        metadata = json.loads((directory / "config.json").read_text())["text_config"]
        self.config = Qwen4MoeTextConfig(**metadata)
        self.config._attn_implementation = "eager"
        self.router_dtype = router_dtype
        self.config._experts_implementation = "eager"
        self.config.use_kernelized_func = False
        self.config.use_cache = False
        self.device = torch.device(device)
        self.dtype = dtype
        self.grouped_experts = False
        self.checkpoint = Checkpoint(directory, device=self.device, dtype=dtype)
        self.masters = initial.layer_parameters()
        self.compute_dtypes = initial.compute_dtypes
        self.rotary = hf.Qwen4MoeTextRotaryEmbedding(config=self.config).to(self.device)
        with torch.device("meta"):
            final = hf.Qwen4MoeTextGatedResidual(self.config, use_combine=False)
        self.final = self.checkpoint.configure(
            final, PREFIX + "hyper_connection_mixer."
        )
        self.head = self.checkpoint.placed(self.checkpoint.tensor("lm_head.weight"))

    def hidden(self, ids):
        values = self.checkpoint.tensor(PREFIX + "embed_tokens.weight")[ids.cpu()]
        return self.checkpoint.placed(values).repeat(1, 1, self.config.hc_count)

    def materialize(self, i, grads=False):
        factors = {
            name: value.to(
                device=self.device,
                dtype=self.dtype or self.compute_dtypes[f"blocks.{i}.{name}"],
            )
            .detach()
            .requires_grad_(grads)
            for name, value in self.masters.get(i, {}).items()
        }
        return layer(
            self.checkpoint,
            self.config,
            i,
            factors,
            self.router_dtype,
            grouped=self.grouped_experts,
        ), factors

    def head_loss(self, hidden, targets, denominator, grads):
        total = torch.zeros((), device=self.device, dtype=torch.float64)
        adjoints = []
        for x, labels in zip(
            hidden.split(64, dim=1), targets.split(64, dim=1), strict=True
        ):
            x = x.detach().requires_grad_(grads)
            logits = F.linear(self.final(x), self.head)
            loss = (
                F.cross_entropy(
                    logits.flatten(0, 1).float(), labels.flatten(), reduction="sum"
                )
                / denominator
            )
            total += loss.detach().double()
            if grads:
                adjoints.append(torch.autograd.grad(loss, x)[0])
        return total.item(), torch.cat(adjoints, dim=1) if grads else None

    def block_inputs(self, x, ids):
        positions = torch.arange(ids.size(1), device=self.device)[None, None].expand(
            3, 1, -1
        )
        return dict(
            position_embeddings=self.rotary(x, positions),
            ple_input_ids=ids,
            attention_mask=hf.create_compression_mask(self.config, x, None),
        )

    def microbatch(self, sequence, denominator, grads):
        ids = sequence[:-1].to(self.device, dtype=torch.long).unsqueeze(0)
        self.grouped_experts = self.device.type == "cuda" and ids.shape[1] > 4096
        targets = sequence[1:].to(self.device, dtype=torch.long).unsqueeze(0)
        boundaries = []
        with torch.no_grad():
            x = self.hidden(ids)
            kwargs = self.block_inputs(x, ids)
            for i in range(self.config.num_hidden_layers):
                if grads and i >= min(self.masters):
                    boundaries.append(x.cpu())
                block, _ = self.materialize(i)
                x = block(x, **kwargs)
                del block
                gc.collect(2 if self.device.type == "cpu" else 0)
        loss, dy = self.head_loss(x, targets, denominator, grads)
        if not grads:
            return loss
        for i in reversed(range(min(self.masters), self.config.num_hidden_layers)):
            block, factors = self.materialize(i, True)
            x = boundaries.pop().to(self.device).requires_grad_()
            out = block(x, **kwargs)
            dx, *dp = torch.autograd.grad(
                out, (x, *factors.values()), dy, allow_unused=True
            )
            for master, grad in zip(self.masters.get(i, {}).values(), dp, strict=True):
                if grad is not None:
                    cpu = grad.to(device="cpu", dtype=torch.float32)
                    if master.grad is None:
                        master.grad = cpu
                    else:
                        master.grad.add_(cpu)
            dy = dx
            del block, factors, x, out, dp
            gc.collect(2 if self.device.type == "cpu" else 0)
        return loss


def run(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = torch.load(args.tokens, weights_only=True).reshape(-1)
    initial = RankArchive(args.initial)
    if args.implementation == "workload-eager":
        from .paired import WorkloadTrainer

        model = WorkloadTrainer(args.model, initial, device="cuda", dtype=None)
    else:
        model = Trainer(args.model, initial, args.router_dtype)
    masters = [v for group in model.masters.values() for v in group.values()]
    optim = torch.optim.AdamW(
        masters, lr=args.lr, eps=args.eps, weight_decay=0.0, foreach=False
    )
    report = []
    sequences = [
        ids[j * args.length : (j + 1) * args.length + 1] for j in range(args.sequences)
    ]
    if any(len(x) != args.length + 1 for x in sequences):
        raise ValueError("insufficient token IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    public_records = (
        json.loads((args.public / "updates.json").read_text()) if args.public else None
    )
    if public_records is not None and (
        len(public_records) != len(range(args.updates + 1))
        or any(
            r["lr"] != args.lr or r.get("eps", 1e-8) != args.eps
            for r in public_records[:-1]
        )
    ):
        raise ValueError("reference and public optimizer schedules differ")
    if args.public:
        from .compare import validate_samples

        for step in range(1, args.updates + 1):
            path = args.public / f"step-{step}.pt"
            if path.exists():
                validate_samples(torch.load(path, weights_only=True)["tensors"])
    for i in range(args.updates + 1):
        start = time.perf_counter()
        grads = i < args.updates
        loss = 0.0
        for document, x in enumerate(sequences, 1):
            loss += model.microbatch(x, args.length * args.sequences, grads)
            if len(sequences) > 1:
                print(f"step {i + 1}, document {document}/{len(sequences)}", flush=True)
        if grads:
            optim.step()
        record = dict(
            loss=loss,
            implementation=args.implementation,
            router_dtype=model.router_dtype,
            stable_selection=args.stable_selection
            or args.implementation == "workload-eager",
            seconds=time.perf_counter() - start,
            device_peak_bytes=torch.cuda.max_memory_allocated(),
        )
        if public_records is not None:
            public_loss = public_records[i]["loss"]
            record["public_loss"] = public_loss
            record["loss_within_tolerance"] = abs(
                loss - public_loss
            ) <= LOSS_ABSOLUTE_TOLERANCE + LOSS_RELATIVE_TOLERANCE * abs(loss)
        if grads and args.public:
            from .compare import compare_step

            record["comparison"] = compare_step(
                initial, args.public, i + 1, model.masters, optim, args.output
            )
        optim.zero_grad(set_to_none=True)
        report.append(record)
        print("step", i + 1, record, flush=True)
        (args.output / "reference.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokens", "initial", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--public", type=Path)
    p.add_argument(
        "--implementation",
        choices=("upstream", "workload-eager"),
        default="upstream",
        help="Choose Transformers or the eager workload for the comparison.",
    )
    p.add_argument(
        "--router-dtype", choices=("upstream", "float32"), default="upstream"
    )
    p.add_argument(
        "--stable-selection",
        action="store_true",
        help="Use upstream's stable sparse-index tie order.",
    )
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--sequences", type=int, default=1)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--eps", type=float, default=1e-8)
    args = p.parse_args()
    with (
        patch.object(
            hf,
            "select_topk_indices",
            partial(hf.select_topk_indices, deterministic=True),
        )
        if args.stable_selection
        else nullcontext()
    ):
        run(args)
