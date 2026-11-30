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

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        The input array.

    Returns
    -------
    (i, j) : tuple(int)
        The row and columnd index of the maximum.

    Raises
    ------
    ValueError
        If the input is not a numpy array or
        if the shape is not 2D.
    """
    i = 0
    j = 0

    # TODO

    if not isinstance(X, np.ndarray):
        raise ValueError("The input is not a numpy array")

    if len(X.shape) != 2:
        raise ValueError("The shape of the input is not 2D")

    n_samples = X.shape[0]
    n_features = X.shape[1]

    n = n_samples * n_features

    maximum = None
    for k in range(n):  # k  = i * n_features + j
        i_bis = k // n_features
        j_bis = k % n_features

        if maximum is None or X[i_bis][j_bis] >= maximum:
            maximum = X[i_bis][j_bis]
            i, j = i_bis, j_bis

    return i, j


def wallis_product(n_terms):
    """Implement the Wallis product to compute an approximation of pi.

    See:
    https://en.wikipedia.org/wiki/Wallis_product

    Parameters
    ----------
    n_terms : int
        Number of steps in the Wallis product. Note that `n_terms=0` will
        consider the product to be `1`.

    Returns
    -------
    pi : float
        The approximation of order `n_terms` of pi using the Wallis product.
    """
    # XXX : The n_terms is an int that corresponds to the number of
    # terms in the product. For example 10000.

    pi = 1.0

    if n_terms < 0:
        raise ValueError("The n_terms input is negative")
    elif n_terms == 0:
        return pi
    else:
        for k in range(1, n_terms+1):
            pi *= (4 * (k**2))/(4 * (k**2) - 1)
        pi *= 2

    return pi
