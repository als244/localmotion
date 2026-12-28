"""Packed token views and sequence boundaries shared by supplied text models."""

from dataclasses import replace
from math import ceil

from localmotion.parallelism import InputFieldPlacement, OutputPlacement
from localmotion.training.components import (
    InputAdapter,
    InputView,
    RepresentativePattern,
    RepresentativeSample,
    UniformIntegers,
)
from localmotion.training.components.preparation import scale_microbatch_sizes
from localmotion_client.config.preparation import PresetDefaults
from localmotion_client.inputs.shapes import BufferShape
from localmotion_client.preparation import BuildCandidates, PlanningOptions
from localmotion_client.protocol.inputs import Capacity, InputSchema, TensorField

TOKENS = ("inputs", "tokens")
LENGTHS = ("inputs", "sequence_lengths")
BOUNDARIES = ("inputs", "context_boundaries")
DATUM_OFFSETS = ("loss_inputs", "datum_offsets")


def context_inputs(config, schema, placement, *, replicated=()):
    """Slice aligned fields only after packing complete logical documents."""
    size = placement.partitions.size
    # Head exchanges need aligned shards. Latent attention instead gathers
    # a shared KV bank and leaves query heads local.
    arch = config.architecture
    heads, kv = arch.get("n_heads"), arch.get("n_kv_heads")
    if (
        heads is not None
        and kv is not None
        and (heads % size or (kv % size and size % kv))
    ):
        raise ValueError(
            "context size must split whole query heads and aligned KV groups"
        )
    if any(
        arch[field] % size
        for field in ("lin_k_heads", "lin_v_heads", "linear_num_heads")
        if field in arch
    ):
        raise ValueError("context size must evenly divide the recurrent head counts")
    fields = []
    for field in schema.fields:
        path = tuple(field.path)
        if path in replicated:
            fields.append(InputFieldPlacement(path, "replicate"))
        elif (
            field.batching == "pack"
            and field.pack_axis == 0
            and tuple(field.shape[:1]) == ("position",)
            and all(isinstance(n, int) for n in field.shape[1:])
        ):
            fields.append(InputFieldPlacement(path, "slice", 0))
        else:
            raise ValueError("context parallelism requires aligned packed token fields")
    resolved = replace(
        placement,
        fields=fields,
        outputs={
            "logprobs": OutputPlacement("concat", 0),
            "sequence_nll": OutputPlacement("sum"),
        },
    )
    if (placement.fields or placement.outputs) and resolved != placement:
        raise ValueError("context input placement conflicts with the decoder schema")
    return resolved


def schema(config):
    return InputSchema(
        [
            TensorField(
                ("tokens",),
                "int64",
                ("position",),
                "pack",
                0,
                minimum=0,
                maximum=config.architecture["vocab_size"] - 1,
            )
        ],
        [
            Capacity("token_capacity", "tokens", "sum", ("tokens",), 0, scheduled=True),
            Capacity("max_sequence_length", "tokens", "max", ("tokens",), 0),
            Capacity("max_sequences", "sequences", "count"),
        ],
    )


def adapter(config, layout):
    (size,) = layout.buffer.fields[TOKENS]
    placement = layout.placement
    metadata = []
    if placement.context_parallel:
        peers = placement.partitions.size
        if size % peers:
            raise ValueError(
                "logical microbatch tokens must divide evenly across context ranks"
            )
        # Physical shard edges in local coordinates. The first edge gives the
        # negative global start. Combine with the full document offsets to
        # locate fragments without specializing graphs to a process rank.
        metadata.append(
            TensorField(BOUNDARIES, "int32", (peers + 1,), minimum=-size, maximum=size)
        )
    elif any(layout.local_shape(p) != s for p, s in layout.buffer.fields.items()):
        raise ValueError("packed attention requires complete sequences per worker")
    capacity = int(
        layout.limits.get("max_sequence_length", config.architecture["max_seq_len"])
    )
    slots = layout.buffer.max_datums + ceil(size / capacity)
    per_sequence = any(
        key.split(".")[-1] == "sequence_nll" for key in layout.datum_outputs
    )
    if per_sequence:
        metadata.append(
            TensorField(
                DATUM_OFFSETS,
                "int32",
                (layout.buffer.max_datums + 1,),
                minimum=0,
                maximum=size,
            )
        )

    def fill(context, arrays):
        if placement.context_parallel:
            rank = placement.partitions.index(context.routed.logical_rank)
            for peer in range(peers + 1):
                arrays[BOUNDARIES][peer] = (peer - rank) * (size // peers)
        lengths = arrays[LENGTHS]
        end = 0
        for index, region in enumerate(context.routed.owner.regions):
            (span,) = region.fields[TOKENS]
            if span.start != end or span.stop - span.start > capacity:
                raise ValueError("packed input regions violate sequence geometry")
            lengths[index] = span.stop - span.start
            end = span.stop
        if per_sequence:
            # Each CP worker returns its own intersection with each document.
            # The output placement sums the fixed number of partials per pack.
            start = (
                placement.region(TOKENS, (size,), context.routed.logical_rank)[0].start
                or 0
            )
            width = layout.local_shape(TOKENS)[0]
            offsets = arrays[DATUM_OFFSETS]
            offsets[0] = 0
            total = 0
            for slot in range(layout.buffer.max_datums):
                total += (
                    int(lengths[slot])
                    if slot < len(context.routed.owner.regions)
                    else 0
                )
                offsets[slot + 1] = min(width, max(0, total - start))
        # Padding is its own causal sequence(s), never a continuation of a Datum.
        # Its slots are reserved in addition to the public sequence-count bound.
        index = len(context.routed.owner.regions)
        while end < size:
            amount = min(capacity, size - end)
            lengths[index] = amount
            index += 1
            end += amount

    return InputAdapter(
        views=[
            InputView(p, p, (1, *layout.local_shape(p))) for p in layout.buffer.fields
        ],
        metadata=[
            TensorField(LENGTHS, "int32", (slots,), minimum=0, maximum=capacity),
            *metadata,
        ],
        fill=fill,
        padding_safe=True,
    )


def _check(context):
    placement = context.parallelism.inputs
    if placement is None:
        raise ValueError("packed preparation requires explicit input ownership")
    capacity = context.model.config["architecture"]["max_seq_len"]
    for batch in context.batches:
        if batch.limits.keys() != {
            "token_capacity",
            "max_sequence_length",
            "max_sequences",
        }:
            raise ValueError(
                "packed text requires token, sequence-length and sequence-count limits"
            )
        if any(type(value) is not int or value < 1 for value in batch.limits.values()):
            raise ValueError("packed text capacities must be positive integers")
        if batch.limits["max_sequence_length"] > capacity:
            raise ValueError("sequence-length limit exceeds model rotary capacity")
        if batch.limits["token_capacity"] >= 2**31:
            raise ValueError("packed offsets require fewer than 2**31 tokens")
        if batch.limits["max_sequences"] >= 2**31:
            raise ValueError("sequence count exceeds int32 metadata capacity")
        if batch.typical.keys() - {"sequence_length"}:
            raise ValueError("unknown packed text timing hint")
        typical = batch.typical.get("sequence_length", 1)
        if type(typical) is not int or not 1 <= typical <= min(
            batch.limits["max_sequence_length"], batch.limits["token_capacity"]
        ):
            raise ValueError("typical sequence length must satisfy the hard limits")
    return placement.partition_count


def defaults(context, *, preset):
    partitions = _check(context)
    sizes = set()
    capacities = []
    for batch in context.batches:
        cap = batch.limits["token_capacity"]
        full = max(1, cap // partitions)
        capacities.append(full)
        unit = min(batch.limits["max_sequence_length"], full)
        # Keep a small case and compare two larger shapes. For short records
        # prefer whole-update divisors, bounded so a large global batch alone
        # cannot force a huge capture.
        sizes.add(unit)
        for multiple, target in ((2, 4096), (4, 16384)):
            size = min(unit * multiple, full)
            anchor = full
            while anchor > target and anchor % 2 == 0:
                anchor //= 2
            if full >= 4096 and size < anchor <= target and 4 * unit < min(full, 16384):
                size = anchor
            sizes.add(size)
    # Compare full-capacity updates at each shape, plus a single microbatch for
    # small calls. Expansion rejects cross-products exceeding the global cap;
    # packing still checks the actual complete sequences against each layout.
    candidates = context.requested.candidates
    selected_sizes = (
        {case.microbatch_size for case in candidates.cases}
        if candidates.cases is not None
        else candidates.microbatch_sizes or sizes
    )
    counts = {
        1,
        *(
            full // size
            for full in capacities
            for size in selected_sizes
            if size <= full
        ),
    }
    return PresetDefaults(
        preset=preset,
        candidates=BuildCandidates(microbatch_sizes=sorted(sizes)),
        planning=PlanningOptions(microbatch_counts=sorted(counts)),
    )


def default_max_datums(context, case):
    # Store any increase in the resolved BuildCase. Reopening older Plans
    # must reproduce their original buffer shapes even with a timing hint.
    if "max_sequences" in context.microbatch_limits:
        return None
    parts = context.parallelism.inputs.partition_count
    sizes = scale_microbatch_sizes(
        case.microbatch_size, parts, context.partition_shares
    )
    slots = 0
    increase = False
    for batch in context.batches:
        limits = batch.limits
        typical = batch.typical.get("sequence_length", limits["max_sequence_length"])
        for size in sizes:
            base = _slots(limits, size)
            needed = min(limits["max_sequences"], ceil(size / typical))
            increase |= needed > base
            slots = max(slots, base, needed)
    return slots if increase else None


def _slots(limits, size):
    return min(limits["max_sequences"], 8 * ceil(size / limits["max_sequence_length"]))


def describe_buffer(context, batch, physical):
    typical = context.batches[batch].typical.get("sequence_length")
    if typical is None:
        return None
    (size,) = physical.fields[TOKENS]
    slots = physical.max_datums
    fraction = min(1, slots * typical / size)
    message = (
        f"{size:,} tokens, {slots:,} sequence slots. At {typical:,} positions "
        f"per sequence, slots allow up to {fraction:.0%} fill."
    )
    if fraction < 0.75:
        message += " Check max_sequences_per_microbatch and global max_sequences."
    return message


def buffers(context, batch, paths, case):
    partitions = _check(context)
    size = case.microbatch_size
    if not 0 < size < 2**31:
        raise ValueError("packed microbatch size must fit int32 offsets")
    limits = context.batches[batch].limits
    slot_limit = context.microbatch_limits.get("max_sequences")
    if (
        slot_limit is not None
        and case.max_datums is not None
        and case.max_datums > slot_limit
    ):
        raise ValueError("a text build case exceeds the microbatch max_sequences limit")
    # Reserve packing headroom per microbatch, not the entire global batch's
    # sequence allowance. Empty sequence slots also cost kernel workspace.
    sizes = scale_microbatch_sizes(size, partitions, context.partition_shares)
    tails = {
        tuple(field.path): tuple(field.shape[1:]) for field in context.schema.fields
    }
    return tuple(
        BufferShape(
            case.max_datums
            if case.max_datums is not None
            else slot_limit or _slots(limits, part_size),
            {p: (part_size, *tails[p]) for p in paths},
        )
        for part_size in sizes
    )


def representative(context, batch, physical):
    _check(context)
    settings = context.batches[batch]
    (size,) = physical.fields[TOKENS]
    length = min(
        size,
        settings.limits["max_sequence_length"],
        settings.typical.get("sequence_length", settings.limits["max_sequence_length"]),
    )
    count = min(
        physical.max_datums, size // length, settings.limits["token_capacity"] // length
    )
    values = {}
    for field in context.schema.fields:
        path = tuple(field.path)
        if path not in physical.fields:
            continue
        if field.default is not None:
            values[path] = field.default
        elif (
            field.dtype.startswith("int")
            and field.minimum is not None
            and field.maximum is not None
        ):
            # Token ids: one repeated id would make every position collide in
            # work that accumulates by token, which no text does.
            values[path] = UniformIntegers(field.minimum, field.maximum)
        else:
            values[path] = True if field.dtype == "bool" else 0
            if path == ("loss_inputs", "target_probs"):
                values[path] = 1.0 / field.shape[-1]
    return RepresentativePattern(
        "packed_sequence_length_hint",
        [RepresentativeSample(values, {"position": length}, count=count)],
    )
