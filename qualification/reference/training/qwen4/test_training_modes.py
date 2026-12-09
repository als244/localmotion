"""Two optimizer updates for each fine-tuning mode against independent PyTorch."""

import json
from functools import partial

import pytest
import torch
from safetensors.torch import save_file

from localmotion.training.components import load_registry
from localmotion_client import LoRA, Model
from localmotion_workloads.models.catalog import reader
from localmotion_workloads.models.families.qwen.qwen4moe.config import to_huggingface


@pytest.mark.parametrize("mode", ("lora", "last-two"))
def test_two_update_reference(tmp_path, monkeypatch, mode):
    hf = pytest.importorskip("transformers.models.qwen4_moe")
    from transformers.models.qwen4_moe import modeling_qwen4_moe

    from qualification.reference.training.qwen4.decoder import attach_adapters

    # With two index heads an entire candidate can receive exactly zero after
    # ReLU. Use upstream's stable tie mode to compare the same discrete choice.
    monkeypatch.setattr(
        modeling_qwen4_moe,
        "select_topk_indices",
        partial(modeling_qwen4_moe.select_topk_indices, deterministic=True),
    )

    torch.manual_seed(1401)
    adapters = mode == "lora"
    settings = Model(
        "qwen4moe",
        config={"preset": "tiny", "architecture": {"n_layers": 4}},
        precision={"compute_dtype": "float32", "lora_dtype": "float32"},
        **(
            {"lora": LoRA(rank=16, alpha=16)}
            if adapters
            else {"trainable": ("blocks.2.*", "blocks.3.*")}
        ),
    )
    local = (
        load_registry(["localmotion-workloads"])
        .resolve_model(settings.name, settings=settings)
        .create()
    )
    meta = to_huggingface(local.config)
    config = hf.Qwen4MoeTextConfig(**meta)
    config._attn_implementation = config._experts_implementation = "eager"
    config.use_kernelized_func = config.use_cache = False
    reference = hf.Qwen4MoeForCausalLM(config).float().requires_grad_(False)
    (tmp_path / "config.json").write_text(json.dumps(meta))
    save_file(reference.state_dict(), tmp_path / "model.safetensors")
    with reader("qwen4moe")(tmp_path) as checkpoint, torch.no_grad():
        for name, value in local.state_dict().items():
            if "lora_" not in name:
                value.copy_(
                    checkpoint.sources(name, local.config).read(checkpoint.reader)
                )
    trained = {name: p for name, p in local.named_parameters() if p.requires_grad}
    factors = {}
    if adapters:
        assert all("lora_" in name for name in trained)
        for name, p in trained.items():
            _, index, suffix = name.split(".", 2)
            factors.setdefault(int(index), {})[suffix] = torch.nn.Parameter(
                p.detach().clone()
            )
        reference_parameters = [p for layer in factors.values() for p in layer.values()]
    else:
        for block in reference.model.layers[-2:]:
            block.requires_grad_(True)
        reference_parameters = [p for p in reference.parameters() if p.requires_grad]
        assert all(name.startswith(("blocks.2.", "blocks.3.")) for name in trained)
    local_optim, ref_optim = [
        torch.optim.AdamW(params, lr=0.0003, eps=1e-6, weight_decay=0, foreach=False)
        for params in (list(trained.values()), reference_parameters)
    ]
    tokens = torch.randint(3, local.config.vocab_size, (1, 42))
    targets = tokens.roll(-1, -1).flatten()
    first = local.blocks[0].moe.experts.gate_up_weight.detach().clone()

    class RefState:
        def __init__(self, which):
            self.which = which

        def tensor(self, key):
            p = reference.get_parameter(key)
            if self.which == "gradient":
                return p.grad
            if self.which == "weight":
                return p
            return ref_optim.state[p][self.which]

    with reader("qwen4moe")(tmp_path) as checkpoint:
        for step in range(3):
            for index, params in factors.items():
                attach_adapters(reference.model.layers[index], params)
            output = local(tokens)
            expected = reference(input_ids=tokens).logits
            torch.testing.assert_close(output, expected, rtol=2e-4, atol=2e-5)
            if step == 2:
                break
            for opt, logits in ((local_optim, output), (ref_optim, expected)):
                opt.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), targets
                ).backward()
                opt.step()
            for name, p in trained.items():
                _, index, suffix = name.split(".", 2)
                if p.grad is None:
                    assert not adapters and ".indexer." in name
                    continue
                for which, actual in (
                    ("gradient", p.grad),
                    ("weight", p),
                    *local_optim.state[p].items(),
                ):
                    if which == "step":
                        continue
                    if adapters:
                        rp = factors[int(index)][suffix]
                        matched = {"gradient": rp.grad, "weight": rp}.get(which)
                        if matched is None:
                            matched = ref_optim.state[rp][which]
                    else:
                        matched = checkpoint.sources(name, local.config).read(
                            RefState(which)
                        )
                    torch.testing.assert_close(
                        actual, matched, rtol=3e-4, atol=1e-5, msg=f"{name} {which}"
                    )
                if adapters and step == 1:
                    assert p.grad.count_nonzero(), name
        assert torch.equal(first, local.blocks[0].moe.experts.gate_up_weight)
