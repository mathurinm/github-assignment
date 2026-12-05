"""Assignment - making a sklearn estimator.

The goal of this assignment is to implement by yourself a scikit-learn
estimator for the OneNearestNeighbor and check that it is working properly.

The nearest neighbor classifier predicts for a point X_i the target y_k of
the training sample X_k which is the closest to X_i. We measure proximity with
the Euclidean distance. The model will be evaluated with the accuracy (average
number of samples corectly classified). You need to implement the `fit`,
`predict` and `score` methods for this class. The code you write should pass
the test we implemented. You can run the tests by calling at the root of the
repo `pytest test_sklearn_questions.py`.

We also ask to respect the pep8 convention: https://pep8.org. This will be
enforced with `flake8`. You can check that there is no flake8 errors by
calling `flake8` at the root of the repo.

Finally, you need to write docstring similar to the one in `numpy_questions`
for the methods you code and for the class. The docstring will be checked using
`pydocstyle` that you can also call at the root of the repo.
"""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.base import ClassifierMixin
from sklearn.utils.validation import check_X_y
# check_array import removed, it caused error F401 ("imported but unused")
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import validate_data
from sklearn.utils.multiclass import check_classification_targets


class OneNearestNeighbor(ClassifierMixin, BaseEstimator):
    """OneNearestNeighbor classifier."""

    def __init__(self):  # noqa: D107
        pass

    def fit(self, X, y):
        """Store the training data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The training points.
        y : ndarray of shape (n_samples,)
            The training labels.

        Returns
        -------
        self : OneNearestNeighbor
            The fitted classifier.
        """
        # validate_data also records n_features_in_, which check_estimator needs
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        # 1-NN has no training step, it only memorizes the data
        self.X_train_ = X
        self.y_train_ = y
        return self

    def predict(self, X):
        """Predict the label of the closest training point.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The points to classify.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The predicted labels.
        """
        check_is_fitted(self)
        # reset=False checks X has the same number of features as in fit
        X = validate_data(self, X, reset=False)
        y_pred = np.full(
            shape=len(X), fill_value=self.classes_[0],
            dtype=self.classes_.dtype
        )

        # Broadcasting gives all test-to-train distances at once, no loop
        distances = np.linalg.norm(
            X[:, np.newaxis, :] - self.X_train_[np.newaxis, :, :],
            axis=2
        )
        # Keep the label of the closest training point
        y_pred[:] = self.y_train_[np.argmin(distances, axis=1)]
        return y_pred

    def score(self, X, y):
        """Return the accuracy on the given data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The points to classify.
        y : ndarray of shape (n_samples,)
            The true labels.

        Returns
        -------
        score : float
            The fraction of correctly classified points.
        """
        X, y = check_X_y(X, y)
        y_pred = self.predict(X)

        # The assignment evaluates the model with accuracy
        return np.mean(y_pred == y)
