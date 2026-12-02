"""Compare two outstanding expert calls on shared and dedicated H100 runtimes."""

import os
from contextlib import ExitStack
from itertools import islice


def run(options, rank):
    import torch
    import torch.distributed as dist
    from mlops.expert_parallel import QuackMoE, QuackMoELoRA

    from localmotion_workloads.integrations import expert_parallel as resources

    config = resources.configuration(options["config"])
    device = torch.device("cuda", 0)
    with ExitStack() as owned:
        runtime = resources.initialize(
            name="experts",
            device=device,
            groups={"exchange": dist.group.WORLD},
            options=options,
        )
        owned.callback(runtime.close)
        torch.manual_seed(127 + rank)
        layers = []
        for name in islice(resources.layer_names(options), 2):
            if "lora" in options:
                layer = QuackMoELoRA.from_resource(
                    config,
                    name,
                    device=device,
                    lora=resources.lora_configuration(options["lora"]),
                )
            else:
                layer = QuackMoE.from_resource(config, name, device=device)
            owned.callback(layer.close)
            layers.append(layer)
        assert len(layers) == 2
        weights = [layer.gate_up_weight.to(torch.bfloat16) for layer in layers]
        assert not torch.equal(*weights)
        inputs = [
            torch.randn(128, 128, device=device, dtype=torch.bfloat16).requires_grad_()
            for _ in layers
        ]
        outputs = [layer(x) for layer, x in zip(layers, inputs, strict=True)]
        values = list(outputs)
        for layer, x, output in reversed(
            list(zip(layers, inputs, outputs, strict=True))
        ):
            params = [value for value in layer.parameters() if value.requires_grad]
            values.extend(
                torch.autograd.grad(output, [x, *params], torch.randn_like(x))
            )
        return [value.detach().float().cpu() for value in values]


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        str(local_rank) if visible is None else visible.split(",")[local_rank]
    )
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=torch.device("cuda", 0))
    try:
        ranks = dist.get_world_size()
        config = dict(
            ep_size=ranks,
            num_experts=2 * ranks,
            top_k=2,
            model_dim=128,
            expert_hidden_dim=128,
            tokens_per_rank=128,
            router_dtype="bfloat16",
            router_weight_grad_dtype="float32",
            weight_grad_dtype="float32",
            share_expert_banks=True,
            gemm_tuned=False,
            init_std=0.08,
        )
        for extra in ({}, {"lora": dict(rank=16, alpha=16, gradient_dtype="float32")}):
            options = {"config": config, **extra}
            expected = run(
                {**options, "layers": ["layer.0", "layer.1"]}, dist.get_rank()
            )
            actual = run({**options, "runtime": "shared"}, dist.get_rank())
            for first, second in zip(actual, expected, strict=True):
                torch.testing.assert_close(first, second, rtol=1e-5, atol=1e-6)
            print(
                f"rank {dist.get_rank()}: {len(actual)} outputs and gradients match "
                f"across two outstanding calls (LoRA={bool(extra)})",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
