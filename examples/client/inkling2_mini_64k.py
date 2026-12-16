"""Fine-tune Inkling-2-Mini on one 64K text sequence per optimizer update."""

from localmotion_client.text import text_build_candidates

from .inkling2_mini_lora import train


def main():
    train(
        "inkling2_mini_64k",
        device_gib=30,
        sequence_length=65536,
        sequences_per_step=1,
        build_candidates=text_build_candidates(
            microbatch_tokens=[65536],
            retention=["cost-input", "cost-attention"],
        ),
    )


if __name__ == "__main__":
    main()
