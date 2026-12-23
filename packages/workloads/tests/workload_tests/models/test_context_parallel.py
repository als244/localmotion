"""Exercise complete packed models on two CPU ranks with actual collectives."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from mlops.context_parallel import ContextGroup

from localmotion_workloads.models import catalog
from localmotion_workloads.models.decoder.packing import ContextLengths, packed_metadata


def _check_model(family, rank):
    torch.manual_seed(371)
    entry = catalog.entry(f"{family}-tiny")
    model = entry.model_class("mlops")(entry.config())
    independent = "pytorch" in entry.implementations
    reference = entry.model_class("pytorch" if independent else "mlops")(entry.config())
    reference.load_state_dict(model.state_dict())
    optimizers = [
        torch.optim.AdamW(net.parameters(), lr=1e-4, eps=1e-5)
        for net in (reference, model)
    ]
    lengths = torch.empty(5, dtype=torch.int32)
    boundaries = (torch.arange(3, dtype=torch.int32) - rank) * 16
    geometry = ContextLengths(lengths, boundaries)
    for step, docs in enumerate(((1, 19, 12), (32,), (11, 7, 14))):
        lengths.copy_(torch.tensor([*docs, *([0] * (5 - len(docs)))]))
        tokens = torch.randint(0, 128, (1, 32))
        local = tokens.chunk(2, dim=1)[rank]
        packing = packed_metadata(local, geometry, capacity=128)
        positions = torch.cat([torch.arange(n) for n in docs])
        torch.testing.assert_close(packing.positions, positions.chunk(2)[rank])
        assert packing.max_seqlen == 32
        # Evaluate each document separately on the reference. This also
        # detects hidden attention or convolution across document boundaries.
        expect = torch.cat([reference(t) for t in tokens.split(docs, dim=1)], dim=1)
        actual = model(local, geometry)
        torch.testing.assert_close(
            actual, expect.chunk(2, dim=1)[rank], rtol=2e-4, atol=1e-5
        )
        grad = torch.randn_like(expect) * 0.001
        if step == 0:
            grad[:, :16].zero_()
        expect.backward(grad)
        actual.backward(grad.chunk(2, dim=1)[rank])
        full = dict(reference.named_parameters())
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                assert full[name].grad is None
                continue
            # Parameter ownership is unchanged. Reduce each dW once after
            # CP has returned activation gradients to their source rows.
            dist.all_reduce(parameter.grad)
            torch.testing.assert_close(
                parameter.grad,
                full[name].grad,
                rtol=5e-4,
                atol=2e-6,
                msg=lambda e, n=name, i=step: f"{family} {n} step {i}: {e}",
            )
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, full[name], rtol=1e-4, atol=2e-6)
        if entry.mixture:
            # Routing is discrete. Compare new inputs from the same weights.
            reference.load_state_dict(model.state_dict())


def _router_gradients(rank):
    from localmotion_workloads.components.moe_objective import Config, compute

    # Different layer statistics on each peer. All supervised mass belongs
    # to rank one, but both ranks should differentiate the routing objective.
    mask = torch.tensor([[False, False, False, True, True, False]])
    weights = torch.tensor([[2.0, 4.0, 0.0, 0.5, 2.5, 1.0]])
    counts = torch.tensor([[[2, 1, 0], [1, 2, 0]], [[0, 0, 2], [0, 1, 1]]])
    sums = torch.tensor(
        [[[1.4, 1.2, 0.4], [1.2, 1.2, 0.6]], [[0.1, 0.2, 1.7], [0.2, 0.8, 1.0]]]
    )
    for reduction in ("combined", "sum", "mean"):
        config = Config(
            vocab_size=128,
            alignment="position",
            batching="pack",
            model_inputs=(("tokens",),),
            layer_reduction=reduction,
        )

        def evaluate(c, s, n, m, w, size, config=config):
            return compute(
                {
                    "router_counts": c,
                    "router_probability_sum": s,
                    "router_rows": torch.tensor(n),
                    "router_top_k": 1,
                    "context_size": size,
                },
                {},
                {"loss_mask": m, "weights": w},
                {},
                config=config,
            )

        full = sums.sum(0).requires_grad_()
        local = sums[rank].clone().requires_grad_()
        expect = evaluate(counts.sum(0), full, 5, mask, weights, 1)
        actual = evaluate(
            counts[rank],
            local,
            3 - rank,
            mask.chunk(2, 1)[rank],
            weights.chunk(2, 1)[rank],
            2,
        )
        actual.loss.backward()
        expect.loss.backward()
        torch.testing.assert_close(local.grad, full.grad)
        for key in ("valid_tokens", "loss_sum"):
            value = actual.metrics[key].clone()
            dist.all_reduce(value)
            torch.testing.assert_close(value, expect.metrics[key])


def _packed_decoder(name, rank, device):
    """Compare local logits and summed parameter VJPs on the same logical pack."""
    torch.manual_seed(1234)
    entry = catalog.entry(name)
    net = entry.model_class("mlops")(entry.config()).to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    # Keep fixture generation independent of provider tuning and warmup RNG.
    generator = torch.Generator().manual_seed(214)
    edges = (torch.arange(3, device=device, dtype=torch.int32) - rank) * 128

    def logits(x, lengths, **kwargs):
        features = net.token_features(x, sequence_lengths=lengths, **kwargs)
        return net.lm_head(features["head_hidden"])

    for docs in ([256, 0, 0, 0, 0], [11, 0, 145, 99, 1]):
        lengths = torch.tensor(docs, device=device, dtype=torch.int32)
        tokens = torch.randint(0, 96, (1, 256), generator=generator).to(device)

        reference = logits(tokens, lengths)
        dy = torch.randn(reference.shape, generator=generator).to(reference)
        full = torch.autograd.grad(reference, params, dy, allow_unused=True)
        local = logits(
            tokens.chunk(2, 1)[rank].contiguous(), lengths, context_boundaries=edges
        )
        gradients = torch.autograd.grad(
            local, params, dy.chunk(2, 1)[rank].contiguous(), allow_unused=True
        )
        expected = reference.chunk(2, 1)[rank]
        assert (local.float() - expected).norm() < 0.01 * expected.float().norm()
        error = torch.zeros(2, device=device)
        for g, ref in zip(gradients, full, strict=True):
            if ref is None:
                assert g is None
                continue
            total = g.detach().to(torch.float32, copy=True).contiguous()
            dist.all_reduce(total)
            error[0] += (total - ref).square().sum()
            error[1] += ref.float().square().sum()
        assert error[0] < 0.02**2 * error[1], (name, docs, error)


def _cuda_models(rank, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=10),
    )
    try:
        with ContextGroup("context", dist.group.WORLD):
            for name in (
                "inkling2-mini-tiny",
                "qwen4moe-tiny",
                "glm53-tiny",
                "glm53-flash-tiny",
            ):
                _packed_decoder(name, rank, "cuda")
    finally:
        dist.destroy_process_group()


@pytest.mark.cuda
@pytest.mark.slow
def test_packed_sparse_decoders_with_two_gpus(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    mp.spawn(_cuda_models, args=((tmp_path / "group").as_uri(),), nprocs=2)


def _models(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        with ContextGroup("context", dist.group.WORLD):
            _router_gradients(rank)
            _packed_decoder("inkling2-mini-tiny", rank, "cpu")
            for family in (
                "llama3",
                "qwen3",
                "qwen35",
                "olmoe",
                "qwen3moe",
                "qwen35moe",
                "qwen4moe",
            ):
                _check_model(family, rank)
    finally:
        dist.destroy_process_group()


def test_packed_models_forward_gradients_and_adamw(tmp_path):
    mp.spawn(_models, args=((tmp_path / "group").as_uri(),), nprocs=2)
