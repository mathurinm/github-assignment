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
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import validate_data
from sklearn.utils.multiclass import check_classification_targets


class OneNearestNeighbor(ClassifierMixin, BaseEstimator):
    """Classify samples using the nearest training point."""

    def __init__(self):  # noqa: D107
        pass

    def fit(self, X, y):
        """Store the training samples and their class labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training samples.
        y : array-like of shape (n_samples,)
            Class labels for the training samples.

        Returns
        -------
        self : OneNearestNeighbor
            The fitted classifier.
        """
        X, y = validate_data(self, X, y, reset=True)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        self.X_ = X.copy()
        self.y_ = y.copy()
        return self

    def predict(self, X):
        """Predict the label of the nearest training sample for each input.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels. Ties use the first training sample.
        """
        check_is_fitted(self, ["X_", "y_", "classes_"])
        X = validate_data(self, X, reset=False)
        y_pred = np.empty(X.shape[0], dtype=self.y_.dtype)
        for index, sample in enumerate(X):
            squared_distances = np.sum((self.X_ - sample) ** 2, axis=1)
            y_pred[index] = self.y_[np.argmin(squared_distances)]
        return y_pred

    def score(self, X, y):
        """Return the fraction of samples with correctly predicted labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.
        y : array-like of shape (n_samples,)
            True class labels.

        Returns
        -------
        score : float
            Mean classification accuracy, between zero and one.
        """
        X, y = check_X_y(X, y)
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y))
