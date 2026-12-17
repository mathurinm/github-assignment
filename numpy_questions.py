"""Assignment - using numpy and making a PR.

The goals of this assignment are:
    * Use numpy in practice with two easy exercises.
    * Use automated tools to validate the code (`pytest` and `flake8`)
    * Submit a Pull-Request on github to practice `git`.

The two functions below are skeleton functions. The docstrings explain what
are the inputs, the outputs and the expected error. Fill the function to
complete the assignment. The code should be able to pass the test that we
wrote. To run the tests, use `pytest test_numpy_questions.py` at the root of
the repo. It should say that 2 tests ran with success.

We also ask to respect the pep8 convention: https://pep8.org.
This will be enforced with `flake8`. You can check that there is no flake8
errors by calling `flake8` at the root of the repo.
"""
import numpy as np


def max_index(X):
    """Return the index of the maximum in a numpy array.

    Parameter
    X : ndarray of shape (n_samples, n_features)
        The input array.

    Returns (i, j) : tuple(int)
        The row and columnd index of the maximum.
    """
    if not isinstance(X, np.ndarray):
        raise ValueError("The input must be a numpy array.")
    if X.ndim != 2:
        raise ValueError(f"The input must be 2D, got {X.ndim}D instead.")

    i, j = np.unravel_index(np.argmax(X), X.shape)  # to (i, j) shape

    return int(i), int(j)


def wallis_product(n_terms):
    """Implement the Wallis product to compute an approximation of pi.

    Parameter
    n_terms : int
        Number of steps in the Wallis product.

    Returns pi : float
        The approximation of order `n_terms` of pi.
    """
    if n_terms == 0:
        return 1.

    n = np.arange(1, n_terms + 1, dtype=np.float64)
    four_n_squared = 4. * n ** 2
    return 2. * np.prod(four_n_squared / (four_n_squared - 1.))
