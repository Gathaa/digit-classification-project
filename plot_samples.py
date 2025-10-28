"""
plot_samples.py
===============

A simple utility to visualise a few example images from the digits dataset.  This
script loads the data via `sklearn.datasets.load_digits` and displays a grid of
images along with their labels.

Usage::

    python plot_samples.py

"""

from __future__ import annotations

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits


def main() -> None:
    digits = load_digits()
    images, labels = digits.images, digits.target
    # Display the first 12 images
    n = 12
    plt.figure(figsize=(8, 4))
    for i in range(n):
        plt.subplot(3, 4, i + 1)
        plt.imshow(images[i], cmap='gray_r', interpolation='nearest')
        plt.title(f'Label: {labels[i]}')
        plt.axis('off')
    plt.suptitle('Example images from the digits dataset')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


if __name__ == '__main__':
    main()
