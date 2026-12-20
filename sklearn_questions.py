"""Assignment - making a sklearn estimator.

Implement a one-nearest-neighbor classifier using Euclidean distance.
Run pytest test_sklearn_questions.py, flake8, and pydocstyle to validate it.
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
