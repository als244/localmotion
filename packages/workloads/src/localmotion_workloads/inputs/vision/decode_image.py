"""Short-lived, isolated Pillow entry point. Only stdin carries user input."""

import io
import resource
import struct
import sys


def main():
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 384 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    from PIL import Image

    with Image.open(
        io.BytesIO(sys.stdin.buffer.read()), formats=("JPEG", "PNG")
    ) as image:
        if image.width * image.height > int(sys.argv[1]) or getattr(
            image, "is_animated", False
        ):
            raise ValueError("image dimensions or animation exceed bounds")
        sys.stdout.buffer.write(struct.pack("<II", image.height, image.width))
        sys.stdout.buffer.write(image.convert("RGB").tobytes())


if __name__ == "__main__":
    main()
