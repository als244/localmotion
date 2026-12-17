"""Fine-tune all Qwen3.5-9B parameters on UltraChat with a 14 GiB device budget."""

from .qwen35_9b_full import train


def main():
    train("qwen35_9b_full_14gib", device_gib=14)


if __name__ == "__main__":
    main()
