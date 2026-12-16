"""Compare DP8 and EP8 with one 32K LoRA microbatch per rank."""

from localmotion import build_training, parameter_summary
from localmotion_client.parallelism import data_parallel, expert_parallel
from localmotion_client.text import text_build_candidates

from .settings import OUTPUT, RANKS, SEQUENCE_LENGTH, workload

candidates = text_build_candidates(
    microbatch_tokens=[SEQUENCE_LENGTH],
    max_sequence_length=SEQUENCE_LENGTH,
    max_sequences_per_microbatch=1,
    parallelism=[
        data_parallel(RANKS),
        expert_parallel(
            RANKS,
            experts=[
                "layers.*.mlp.experts.gate_up_weight",
                "layers.*.mlp.experts.down_weight",
                "layers.*.mlp.experts.lora_gate_up_b",
                "layers.*.mlp.experts.lora_down_a",
            ],
        ),
    ],
)

if __name__ == "__main__":
    training = workload()
    print(parameter_summary(training), flush=True)
    build_training(OUTPUT / "builds.lm", training, build_candidates=candidates)
