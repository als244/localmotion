"""Independent dense oracle for a sparse teacher and the saved gradients."""

import pytest
import torch
from mlops.lora.config import LoRAConfig
from mlops.lora.linear import LoRAHead
from mlops.modules import LanguageModelHead

from localmotion_workloads.components.distillation import Config, fields
from localmotion_workloads.objectives.distillation import distill


def config(**changes):
    values = dict(
        vocab_size=17,
        alignment="position",
        batching="pack",
        model_inputs=(("tokens",),),
        top_k=4,
    )
    return Config(**{**values, **changes})


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "reverse_kl"},
        {"temperature": 0},
        {"temperature": float("nan")},
        {"top_k": 0},
        {"top_k": 18},
    ],
)
def test_bad_options(options):
    with pytest.raises(ValueError):
        config(**options)


def test_contract():
    ids, probs, mask, weights = fields(config()).fields
    assert ids.shape == probs.shape == ("position", 4)
    assert ids.maximum == 16 and probs.minimum == 0
    assert mask.padding is False and weights.validity == ("loss_mask",)


@pytest.mark.parametrize("mode", ["forward_kl", "soft_ce"])
@pytest.mark.parametrize(
    ("lora", "cap", "vocab", "k"),
    [
        (True, 2.0, 17, 4),
        (False, None, 17, 4),
        (False, 2.0, 17, 1),
        (False, 2.0, 257, 256),
    ],
)
@pytest.mark.parametrize("temperature", [1.0, 2.5])
def test_matches_dense_reference(mode, lora, cap, vocab, k, temperature):
    torch.manual_seed(75)
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    head = LanguageModelHead(8, vocab, logit_softcap=cap)
    if lora:
        head.weight.requires_grad_(False)
        head = LoRAHead(head, LoRAConfig(rank=3, alpha=4.5))
        torch.nn.init.normal_(head.lora_b)
    ids = torch.randint(0, vocab, (2, 5, k), dtype=torch.int32)
    if k > 1:
        ids[..., 0] = ids[..., -1]
        ids[0, 0] = 0
    probs = torch.rand(2, 5, k)
    probs[1, 2] = 0
    mask = torch.rand(2, 5) > 0.25
    mask[0, 0] = True
    mask[1, 2] = False
    weights = torch.rand(2, 5)
    actual = distill(
        hidden, head, ids, probs, mask, weights, temperature, mode, chunk_size=3
    )
    logits = head(hidden)
    teacher = torch.zeros_like(logits).scatter_add_(-1, ids.long(), probs)
    q = torch.nn.functional.normalize(teacher, p=1, dim=-1)
    rows = -q * torch.log_softmax(logits / temperature, -1)
    if mode == "forward_kl":
        rows += torch.special.xlogy(q, q)
    expected = (rows.sum(-1) * weights * mask).sum() * temperature**2
    torch.testing.assert_close(actual, expected)
    params = (hidden, *(p for p in head.parameters() if p.requires_grad))
    for grad, ref in zip(
        torch.autograd.grad(0.4 * actual, params),
        torch.autograd.grad(0.4 * expected, params),
        strict=True,
    ):
        torch.testing.assert_close(grad, ref, atol=3e-6, rtol=2e-5)
    with torch.no_grad():
        torch.testing.assert_close(
            distill(hidden, head, ids, probs, mask, weights, temperature, mode),
            expected,
        )
