"""Compare native FP32 masters, gradients and AdamW moments in bounded slabs."""

import json
import math
from pathlib import Path

import torch

from qualification.numerical.tolerances import (
    LOSS_ABSOLUTE_TOLERANCE,
    LOSS_RELATIVE_TOLERANCE,
    MAXIMUM_RELATIVE_L2,
    MAXIMUM_RELATIVE_L2_OPTIMIZER,
    MINIMUM_COSINE,
    MINIMUM_SIGN_AGREEMENT,
)

from .weights import RankArchive


def parameter(archive, name):
    key = f"master.{name}"
    return archive.tensor(key if key in archive.rows else name)


def statistics(sums):
    xx, yy, xy, diff, signs, count = sums
    return dict(
        relative_l2=math.sqrt(diff / xx) if xx else (0.0 if yy == 0 else None),
        cosine=max(-1.0, min(1.0, xy / math.sqrt(xx * yy)))
        if xx and yy
        else float(xx == yy),
        sign_agreement=signs / count,
        reference_norm=math.sqrt(xx),
        public_norm=math.sqrt(yy),
    )


def add_pairs(acc, x, y):
    values = (
        x.dot(x),
        y.dot(y),
        x.dot(y),
        (x - y).square().sum(),
        (x.sign() == y.sign()).sum(),
    )
    for i, value in enumerate(values):
        acc[i] += value.item()
    acc[-1] += x.numel()


def passes(metric, kind):
    bound = (
        MAXIMUM_RELATIVE_L2_OPTIMIZER
        if kind.endswith("moment")
        else MAXIMUM_RELATIVE_L2
    )
    return (
        metric["relative_l2"] is not None
        and metric["relative_l2"] <= bound
        and metric["cosine"] >= MINIMUM_COSINE
        and metric["sign_agreement"] >= MINIMUM_SIGN_AGREEMENT
    )


def loss_agrees(reference, actual):
    return abs(reference - actual) <= (
        LOSS_ABSOLUTE_TOLERANCE + LOSS_RELATIVE_TOLERANCE * abs(reference)
    )


def training_failures(directory):
    """Audit a completed training comparison, including its final evaluation."""
    steps = json.loads((directory / "reference.json").read_text())
    if len(steps) < 2 or "comparison" in steps[-1]:
        raise ValueError("expected at least one update and a final evaluation")
    failures = []
    for number, row in enumerate(steps, 1):
        reference, actual = (
            (row["reference_loss"], row["workload_loss"])
            if "reference_loss" in row
            else (row["loss"], row["public_loss"])
        )
        if not loss_agrees(reference, actual):
            failures.append(f"step {number} loss")
        if number == len(steps):
            break
        tensors = json.loads((directory / f"tensors-{number}.json").read_text())
        if not tensors:
            raise ValueError(f"step {number} has no parameter comparisons")
        for kind in ("gradient", "master_delta", "first_moment", "second_moment"):
            aggregate = row["comparison"][kind]
            if aggregate.get("tensors", len(tensors)) != len(tensors):
                raise ValueError(f"step {number} has incomplete {kind} coverage")
            count = sum(not passes(result[kind], kind) for result in tensors.values())
            if count or not passes(aggregate, kind):
                failures.append(
                    f"step {number} {kind} "
                    f"({count}/{len(tensors)} tensors outside tolerance)"
                )
    return failures


def sample_indices(size, count):
    # Integer arithmetic gives the same indices for every reader, including the
    # final row of every flattened bank. Small parameters are compared in full.
    if size <= count:
        return torch.arange(size)
    return torch.arange(count, dtype=torch.int64) * (size - 1) // (count - 1)


def optimizer_names(keys):
    return {
        name.removeprefix("optimizer.").removesuffix(".exp_avg")
        for name in keys
        if name.startswith("optimizer.") and name.endswith(".exp_avg")
    }


def validate_samples(samples):
    for name in optimizer_names(samples):
        for key in ("master." + name, "optimizer." + name + ".exp_avg_sq"):
            if key not in samples:
                raise ValueError(f"missing sampled optimizer tensor {key}")


def snapshot_sample(archive, count=4096):
    samples = {}
    for name in archive.rows:
        if name.startswith("master.") or (
            name.startswith("optimizer.") and name.endswith((".exp_avg", ".exp_avg_sq"))
        ):
            value = archive.tensor(name).flatten()
            samples[name] = value[sample_indices(value.numel(), count)]
    # Training checkpoints declare optimizer bindings even when they omit the
    # initial weights manifest's ownership table. A native FP32 parameter can
    # be its own master and therefore has no separate "master." archive entry.
    trainable = set(archive.trainable) | optimizer_names(archive.rows)
    for key in trainable:
        if "master." + key not in samples and key in archive.rows:
            value = archive.tensor(key).flatten()
            samples["master." + key] = value[sample_indices(value.numel(), count)]
    validate_samples(samples)
    return {"count": count, "tensors": samples}


def compare_step(initial, folder, step, masters, optimizer, output):
    sample_file = folder / f"step-{step}.pt"
    sampled = sample_file.exists()
    if sampled:
        samples = torch.load(sample_file, weights_only=True)
        current = samples["tensors"]
        previous = (
            torch.load(folder / f"step-{step - 1}.pt", weights_only=True)["tensors"]
            if step > 1
            else {}
        )
    else:
        current = RankArchive(folder / f"step-{step}")
        previous = initial if step == 1 else RankArchive(folder / f"step-{step - 1}")
    beta = optimizer.param_groups[0]["betas"][0]
    totals = {
        k: [0.0] * 6
        for k in ("gradient", "master_delta", "first_moment", "second_moment")
    }
    records = {}
    expected_names = optimizer_names(current if sampled else current.rows)
    for layer, factors in masters.items():
        for suffix, master in factors.items():
            name = f"blocks.{layer}.{suffix}"
            if master.grad is None:
                if name in expected_names:
                    raise ValueError(f"reference gradient missing for {name}")
                continue
            if name not in expected_names:
                raise ValueError(f"public optimizer binding missing for {name}")
            mom = f"optimizer.{name}.exp_avg"
            get = dict.__getitem__ if sampled else RankArchive.tensor
            public_m = get(current, mom).flatten()
            public_v = get(current, mom + "_sq").flatten()
            prior_m = get(previous, mom).flatten() if step > 1 else None
            public_w = (
                current["master." + name]
                if sampled
                else parameter(current, name).flatten()
            )
            initial_w = parameter(initial, name).flatten()
            state = optimizer.state[master]
            own_m, own_v = (state[k].flatten() for k in ("exp_avg", "exp_avg_sq"))
            own_w = master.flatten()
            own_g = master.grad.flatten()
            if sampled:
                index = sample_indices(master.numel(), samples["count"])
                own_w, initial_w, own_m, own_v, own_g = (
                    t[index] for t in (own_w, initial_w, own_m, own_v, own_g)
                )
            sums = {k: [0.0] * 6 for k in totals}
            for i in range(0, public_w.numel(), 1 << 20):
                tile = slice(i, i + (1 << 20))
                m = public_m[tile]
                g = ((m - beta * prior_m[tile]) if prior_m is not None else m) / (
                    1 - beta
                )
                add_pairs(sums["gradient"], own_g[tile], g)
                add_pairs(sums["first_moment"], own_m[tile], m)
                add_pairs(sums["second_moment"], own_v[tile], public_v[tile])
                add_pairs(
                    sums["master_delta"],
                    own_w[tile] - initial_w[tile],
                    public_w[tile] - initial_w[tile],
                )
            records[name] = {k: statistics(t) for k, t in sums.items()}
            for k in totals:
                totals[k] = [x + y for x, y in zip(totals[k], sums[k], strict=True)]
    if set(records) != expected_names:
        raise ValueError(
            f"reference did not cover {sorted(expected_names - set(records))}"
        )
    (output / f"tensors-{step}.json").write_text(json.dumps(records, indent=2))
    return {
        k: {
            **statistics(t),
            "failed_tensors": sum(not passes(row[k], k) for row in records.values()),
            "tensors": len(records),
        }
        for k, t in totals.items()
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Check completed Qwen4 training comparisons."
    )
    parser.add_argument("directories", type=Path, nargs="+")
    failed = False
    for directory in parser.parse_args().directories:
        try:
            errors = training_failures(directory)
        except (OSError, KeyError, ValueError) as error:
            errors = [f"incomplete comparison ({error})"]
        failed |= bool(errors)
        print(directory, "FAIL" if errors else "PASS", *errors, sep="\n  ")
    raise SystemExit(int(failed))


def verify_public_optimizer(folder):
    """Replay each update from the public moments, independently of decoder drift."""
    initial = RankArchive(folder / "initial")
    updates = json.loads((folder / "updates.json").read_text())
    result = []
    prior = initial
    for step, update in enumerate(updates, 1):
        if not update["lr"]:
            continue
        current = RankArchive(folder / f"step-{step}")
        names = [
            key.removeprefix("optimizer.").removesuffix(".exp_avg")
            for key in current.rows
            if key.startswith("optimizer.") and key.endswith(".exp_avg")
        ]
        maximum_weight_error, maximum_moment_error = 0.0, 0.0
        sums = [0.0] * 6
        for name in names:
            mname = f"optimizer.{name}.exp_avg"
            m = current.tensor(mname).flatten()
            v = current.tensor(mname + "_sq").flatten()
            before, after = (
                parameter(prior, name).flatten(),
                parameter(current, name).flatten(),
            )
            m0 = prior.tensor(mname).flatten() if step > 1 else None
            v0 = prior.tensor(mname + "_sq").flatten() if step > 1 else None
            for i in range(0, m.numel(), 1 << 20):
                s = slice(i, i + (1 << 20))
                grad = (m[s] - 0.9 * m0[s]) * 10 if m0 is not None else 10 * m[s]
                expected_v = 0.001 * grad.square()
                if v0 is not None:
                    expected_v += 0.999 * v0[s]
                expected = before[s].addcdiv(
                    m[s],
                    (v[s] / (1 - 0.999**step)).sqrt() + update.get("eps", 1e-8),
                    value=-update["lr"] / (1 - 0.9**step),
                )
                maximum_weight_error = max(
                    maximum_weight_error, (expected - after[s]).abs().max().item()
                )
                maximum_moment_error = max(
                    maximum_moment_error, (expected_v - v[s]).abs().max().item()
                )
                add_pairs(sums, expected - before[s], after[s] - before[s])
        result.append(
            dict(
                step=step,
                tensors=len(names),
                max_weight_error=maximum_weight_error,
                max_second_moment_error=maximum_moment_error,
                update=statistics(sums),
            )
        )
        prior = current
    return result
