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
