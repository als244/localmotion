"""Rank layouts and node placement for Qwen MoE examples on eight-GPU nodes."""

from dataclasses import replace

from localmotion_client import Resources
from localmotion_client.parallelism import data_parallel, expert_parallel

NODES = 4
GPUS_PER_NODE = 8
RANKS = NODES * GPUS_PER_NODE


def layouts(*, routed_lora=False):
    dp = data_parallel(RANKS, min_shard_bytes=0)
    experts = [
        "blocks.*.moe.experts.gate_up_weight",
        "blocks.*.moe.experts.down_weight",
    ]
    if routed_lora:
        # Only the inner factors have an expert axis. Each shared outer
        # factor is used by all experts and follows the dense parameters.
        experts += [
            "blocks.*.moe.experts.lora_gate_up_b",
            "blocks.*.moe.experts.lora_down_a",
        ]
    ep = expert_parallel(
        RANKS,
        ranks_per_expert_group=GPUS_PER_NODE,
        experts=experts,
        min_shard_bytes=0,
    )
    # Each node computes with its own EP8 group. Shard storage across the
    # four owners of each expert slice and across all ranks for dense weights.
    ep = replace(
        ep,
        default_parameter_storage=dp.default_parameter_storage,
        parameter_storage={
            name: replace(storage, compute_weights="sharded")
            for name, storage in ep.parameter_storage.items()
        },
    )
    return [dp, ep]


def worker_resources(nodes, *, node_count=NODES):
    if len(nodes) != node_count or len(set(nodes)) != node_count:
        if node_count == 1:
            raise ValueError("Choose one service node")
        raise ValueError(f"Choose {node_count} distinct service nodes")
    return [
        Resources(node=node, devices=[index])
        for node in nodes
        for index in range(GPUS_PER_NODE)
    ]
