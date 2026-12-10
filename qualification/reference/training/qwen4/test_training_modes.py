"""Two optimizer updates for each fine-tuning mode against independent PyTorch."""

import json
from functools import partial

import pytest
import torch
from safetensors.torch import save_file

from examples.pipeline.qwen4.settings import last_two_parameters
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
            else {"trainable": last_two_parameters(final_block=3)}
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
            block.mlp.gate.requires_grad_(False)
        reference.model.layers[-1].self_attn.indexer.requires_grad_(False)
        reference_parameters = [p for p in reference.parameters() if p.requires_grad]
        assert all(name.startswith(("blocks.2.", "blocks.3.")) for name in trained)
        assert all(f"blocks.{i}.moe.shared.gate.weight" in trained for i in (2, 3))
    local_optim, ref_optim = [
        torch.optim.AdamW(params, lr=0.0003, eps=1e-6, weight_decay=0.01, foreach=False)
        for params in (list(trained.values()), reference_parameters)
    ]
    frozen_routing = [
        (p, p.detach().clone(), opt)
        for model, opt in ((local, local_optim), (reference, ref_optim))
        for name, p in model.named_parameters()
        if ".indexer." in name
        or name.endswith((".moe.router.weight", ".mlp.gate.weight"))
    ]
    assert frozen_routing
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
                assert p.grad is not None, name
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
        for p, initial, opt in frozen_routing:
            assert not p.requires_grad and p.grad is None and p not in opt.state
            assert torch.equal(p, initial)


def test_training_audit_checks_tensor_directions_and_final_loss(tmp_path):
    from qualification.reference.training.qwen4.compare import training_failures

    good = {"relative_l2": 0.0, "cosine": 1.0, "sign_agreement": 1.0}
    kinds = ("gradient", "master_delta", "first_moment", "second_moment")
    metrics = dict.fromkeys(kinds, good)
    steps = [
        {"loss": 3.0, "public_loss": 3.0, "comparison": metrics},
        {"loss": 2.0, "public_loss": 2.0},
    ]
    report = tmp_path / "reference.json"
    details = tmp_path / "tensors-1.json"
    report.write_text(json.dumps(steps))
    details.write_text(json.dumps({"blocks.0.moe.experts.lora_down_b": metrics}))
    assert training_failures(tmp_path) == []
    details.write_text(
        json.dumps(
            {
                "blocks.0.moe.experts.lora_down_b": {
                    **metrics,
                    "gradient": {**good, "sign_agreement": 0.8},
                }
            }
        )
    )
    steps[-1]["public_loss"] = 1.9
    report.write_text(json.dumps(steps))
    assert training_failures(tmp_path) == [
        "step 1 gradient (1/1 tensors outside tolerance)",
        "step 2 loss",
    ]
    report.write_text(json.dumps(steps[:1]))
    with pytest.raises(ValueError, match="final evaluation"):
        training_failures(tmp_path)
