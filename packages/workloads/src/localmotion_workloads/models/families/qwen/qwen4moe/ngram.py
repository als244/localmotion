"""Deterministic hash constants of the checkpoint's split n-gram vocabulary."""

from functools import lru_cache
from math import isqrt

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def splitmix64(value):
    value = (value + GAMMA) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def is_prime(n):
    return n == 2 or (n > 2 and n % 2 and all(n % d for d in range(3, isqrt(n) + 1, 2)))


@lru_cache
def constants(config, layer):
    heads = (config.ngram_size - 1) * config.heads_per_ngram
    index = config.ple_layer_ids.index(layer + 1)
    candidate = config.ngram_vocab_size_base
    primes = []
    while len(primes) < (index + 1) * heads:
        if is_prime(candidate):
            primes.append(candidate)
        candidate += 1
    sizes = primes[-heads:]
    offsets = [0]
    for size in sizes[:-1]:
        offsets.append(offsets[-1] + size)
    bound = max(1, (((1 << 63) - 1) // config.vocab_size) // 2)
    multipliers = [
        2 * (splitmix64(config.seed + 10007 * index + GAMMA * (i + 1)) % bound) + 1
        for i in range(config.ngram_size)
    ]
    return {
        "layer_multipliers": multipliers,
        "ngram_heads_vocab_sizes": sizes,
        "ngram_heads_offsets": offsets,
    }


def buffer_values(config, name):
    layer, dot, leaf = name.partition(".ple.ple_embedding.")
    if dot:
        return constants(config, int(layer.rsplit(".", 1)[-1])).get(leaf)
    return None
