from dataclasses import replace

import localmotion
from localmotion_client.parallelism import context_parallel, data_parallel


def test_print_primary_and_partial_alternative_without_opening_rank_plans(tmp_path):
    primary = localmotion.SavedPlan(
        "packed",
        {
            "global_batch": {"limits": {"token_capacity": 65536}},
            "build": {"microbatch_size": 16384},
            "microbatch_count": 2,
            "parallelism": context_parallel(data_parallel(4), size=2).to_dict(),
        },
        2.0,
        tuple(
            {"execution_bytes": (i + 1) << 30, "spill_bytes": (8 - i) << 30}
            for i in range(4)
        ),
        False,
        tmp_path / "missing",
        None,
    )
    other = replace(
        primary, name="partial", estimated_step_seconds=None, alternative=True
    )
    header, first, second = localmotion.format_plans(
        {"packed": primary, "partial": other}
    ).splitlines()
    assert "Tok/s/GPU" in header
    assert first.startswith("* packed") and "CP2 on DP4" in first
    assert first.split()[-3:] == ["8,192", "4.00", "8.00"]
    assert second.strip().startswith("partial") and second.count("—") == 2
