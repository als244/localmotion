"""Forward-only reductions respect masks, packed boundaries and empty fragments."""

import itertools

import torch

from localmotion_workloads.models.decoder import heads
from localmotion_workloads.objectives.head.execution import accuracy, sequence_nll


def test_chunked_eval_counts_and_sequence_sums(monkeypatch):
    torch.manual_seed(142)
    head = torch.nn.Linear(4, 9)
    hidden = torch.randn(1, 11, 4)
    logits = head(hidden)
    targets = logits.argmax(-1)
    targets[:, 1::2] = (targets[:, 1::2] + 1) % 9
    mask = torch.tensor([[1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0]], dtype=torch.bool)
    fields = {"head": head, "head_targets": targets, "head_hidden": hidden}
    monkeypatch.setattr(heads, "TARGET_LOGIT_BYTES", 3 * 4 * 9)
    seen = []
    head.register_forward_pre_hook(lambda m, args: seen.append(len(args[0])))
    values = accuracy(fields, mask)
    assert values["top1_correct"] == 3
    assert values["valid_tokens"] == 5
    assert seen == [3, 3, 3, 2]
    edges = torch.tensor([0, 3, 6, 8, 8], dtype=torch.int32)
    actual = sequence_nll(fields, mask, edges)
    expected = (
        -logits.log_softmax(-1).gather(-1, targets[..., None]).flatten()
        * mask.flatten()
    )
    torch.testing.assert_close(
        actual,
        torch.stack([expected[i:j].sum() for i, j in itertools.pairwise(edges)]),
    )
    pieces = []
    for start, end in [(0, 4), (4, 11)]:
        part = {
            **fields,
            "head_hidden": hidden[:, start:end],
            "head_targets": targets[:, start:end],
        }
        pieces.append(
            sequence_nll(
                part, mask[:, start:end], (edges - start).clamp(0, end - start)
            )
        )
    torch.testing.assert_close(actual, sum(pieces))


def test_stacked_nll_ignores_masked_values():
    p = torch.tensor([[-1.0, -2.0], [-3.0, float("nan")]])
    mask = torch.tensor([[True, True], [True, False]])
    result = sequence_nll({"logprobs": p}, mask, None)
    torch.testing.assert_close(result, torch.tensor([3.0, 3.0]))
