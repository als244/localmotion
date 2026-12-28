"""A training export initializes a second service using only Hugging Face files."""

import numpy as np
import pytest
import torch

import localmotion
from localmotion_client import (
    BatchConfig,
    BuildCandidates,
    Memory,
    Model,
    Objective,
    Optimizer,
    Weights,
)
from localmotion_client.buffers import BufferBudget
from localmotion_client.text import text_batch
from workload_tests.service.helpers._text_service_client import logprobs


@pytest.mark.cuda
@pytest.mark.slow
def test_huggingface_after_training_and_cold_import(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    precision = {"compute_dtype": "float32"}
    source = Model(
        "qwen35",
        config={
            "architecture": {
                "n_layers": 2,
                "d_model": 128,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 32,
                "d_ff": 256,
                "vocab_size": 512,
                "max_seq_len": 256,
                "full_attention_interval": 2,
                "lin_k_heads": 2,
                "lin_v_heads": 4,
                "lin_k_head_dim": 32,
                "lin_v_head_dim": 32,
                "partial_rotary_factor": 0.5,
                "zero_centered_norm": True,
            }
        },
        precision=precision,
        initialize=Weights.random(seed=17),
    )
    records = [
        {
            "inputs": {"tokens": list(range(128))},
            "loss_inputs": {"target_tokens": list(range(1, 129))},
        }
    ]
    budget = BufferBudget(16 << 20)

    def create(service, model):
        return service.create_training_client(
            model=model,
            objective=Objective("cross_entropy"),
            optimizer=Optimizer("adamw"),
            memory=Memory(4, 1),
            global_batch=BatchConfig(
                limits={
                    "token_capacity": 128,
                    "max_sequence_length": 128,
                    "max_sequences": 1,
                }
            ),
            build_candidates=BuildCandidates(microbatch_sizes=[128]),
            operations={"step": ["metrics"], "forward": ["logprobs"]},
        ).result(420)

    folder = tmp_path / "export"
    with localmotion.local_client() as service:
        run = create(service, source)
        try:
            before = logprobs(run, records, budget)
            run.step(text_batch([list(range(129))]), optim={"lr": 1e-4}).result(60)
            after = logprobs(run, records, budget)
            assert not np.array_equal(before, after)
            handle = run.export_weights(weights="compute").result(60)
            localmotion.export_huggingface(handle, folder, max_shard_bytes=128 << 10)
        finally:
            run.close().result(60)

    assert (folder / "model.safetensors.index.json").is_file()
    model = Model.from_pretrained(
        str(folder), verify_checksums=True, precision=precision
    )
    with localmotion.local_client() as service:
        run = create(service, model)
        try:
            np.testing.assert_allclose(
                logprobs(run, records, budget), after, rtol=1e-5, atol=1e-5
            )
        finally:
            run.close().result(60)


@pytest.mark.cuda
@pytest.mark.slow
def test_glm_flash_merged_export_from_pretrained_service(tmp_path):
    """A real rank archive omits the FP8 base but retains every trained factor."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from localmotion.checkpoint.logical_weights import logical_weights
    from localmotion_client import LoRA
    from localmotion_client.preparation import MeasurementConfig
    from localmotion_workloads.models.families.glm.glm53_flash.checkpoint import (
        GLMCheckpoint,
    )
    from workload_tests.components.test_glm_components import mark_family
    from workload_tests.initialization.test_glm53_checkpoint import (
        _materialized,
        _write,
    )

    base = tmp_path / "base"
    base.mkdir()
    experts, _ = _write(base, fp8_experts=True)
    mark_family(base, "glm53_flash")
    with localmotion.local_client() as service:
        run = service.create_training_client(
            model=Model.from_pretrained(str(base), lora=LoRA(4, alpha=8)),
            objective=Objective("cross_entropy"),
            optimizer=Optimizer("adamw"),
            global_batch=BatchConfig(
                limits={
                    "token_capacity": 32,
                    "max_sequence_length": 16,
                    "max_sequences": 8,
                }
            ),
            memory=Memory(6, 0.5),
            operations={"step": ["metrics"]},
            build_candidates=BuildCandidates(microbatch_sizes=[32]),
            measurement=MeasurementConfig(
                conditioning_seconds=0.001, measurement_seconds=0.002
            ),
        ).result(600)
        try:
            batch = text_batch([list(range(17)), list(range(17, 34))])
            run.step(batch, optim={"lr": 0.001}).result(120)
            handle = run.export_weights(weights="compute").result(120)
            saved = handle.download(tmp_path / "saved").result(120)
        finally:
            run.close().result(60)

    output = localmotion.export_huggingface(saved, tmp_path / "merged")
    with GLMCheckpoint(output) as checkpoint:
        restored = _materialized(checkpoint.build_model())
        checkpoint.load_into(restored)
    key = "layers.1.mlp.experts."
    with logical_weights(saved) as (_, manifest, state):
        assert manifest.info.frozen_base is not None
        delta = state[key + "lora_down_b"].float() @ state[key + "lora_down_a"].float()
    assert torch.count_nonzero(delta)
    expected = experts[1][1].bfloat16().float() + 2 * delta
    torch.testing.assert_close(
        restored.layers[1].mlp.experts.down_weight, expected.bfloat16(), rtol=0, atol=0
    )
