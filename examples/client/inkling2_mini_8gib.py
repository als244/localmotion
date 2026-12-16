"""Fine-tune Inkling-2-Mini on eight 8K sequences with an 8 GiB device budget."""

from .inkling2_mini_lora import train_8k


def main():
    train_8k("inkling2_mini_8gib", device_gib=8)


if __name__ == "__main__":
    main()
