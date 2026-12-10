from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from PIL import Image


def load_greyscale(path: Path) -> npt.NDArray[np.uint8]:
    with Image.open(path) as image:
        greyscale = image.convert("L")

    return np.asarray(greyscale)


def describe_image(image: npt.NDArray[np.uint8]) -> None:
    height, width = image.shape

    print(f"Height: {height}\t Width: {width}")
    print(f"Dimensions: {image.ndim}\t Pixel count: {image.size:,}")
    print(f"Data type: {image.dtype}")
    print(f"Bytes per element: {image.itemsize}")
    print(f"Total size: {image.nbytes:,} bytes")
    print(f"Minimum intensity: {image.min()}")
    print(f"Maximum intensity: {image.max()}")
    print(f"Mean intensity: {image.mean():.2f}")


def display_image(image: npt.NDArray[np.uint8]) -> None:
    _, ax = plt.subplots()

    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title("Greyscale Image Render")
    ax.set_axis_off()

    plt.show()


def main() -> None:
    path = Path("data/raw/sample.png")
    image = load_greyscale(path)

    describe_image(image)
    display_image(image)


if __name__ == "__main__":
    main()
