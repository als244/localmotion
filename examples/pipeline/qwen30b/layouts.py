"""Build candidates for the eight- and sixteen-GPU Qwen benchmarks."""

from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel, expert_parallel

limits = {"max_sequence_length": 4096, "max_sequences": 128}

benchmark_8 = BuildCandidates(
    microbatch_limits=limits,
    microbatch_sizes=[8192, 16384, 32768, 65536],
    parallelism=[
        data_parallel(8),
        expert_parallel(
            8,
            experts=[
                "blocks.*.moe.experts.gate_up_weight",
                "blocks.*.moe.experts.down_weight",
            ],
        ),
    ],
)

benchmark_16 = BuildCandidates(
    microbatch_limits=limits,
    microbatch_sizes=[65536],
    parallelism=[data_parallel(16), data_parallel(16, ranks_per_replica=8)],
)
