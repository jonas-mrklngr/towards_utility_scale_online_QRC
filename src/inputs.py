"""Random input sequences."""

import numpy as np


def generate_random_sequence(length: int, dimension: int, seed: int) -> np.ndarray:
    """
    Generate an i.i.d. input sequence u_t ~ Uniform[0, 1).

    The IPC (src/ipc.py) maps the inputs to [-1, 1] via 2u-1 and uses normalized
    Legendre polynomials, which are orthonormal only for *uniform* inputs on that
    interval. Do not change the distribution/range without adapting the IPC.

    Uses a local RandomState, so the global numpy RNG is not touched, while the
    generated numbers are identical to the former np.random.seed(seed) version.

    Parameters:
    length (int): Length of the random sequence.
    dimension (int): Dimension of the random sequence.
    seed (int): Random seed for reproducibility.

    Returns:
    np.ndarray: Array of shape (length, dimension) with values in [0, 1).
    """
    rng = np.random.RandomState(seed)
    return rng.uniform(0, 1, (length, dimension))

