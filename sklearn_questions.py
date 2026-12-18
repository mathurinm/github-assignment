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
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import validate_data
from sklearn.utils.multiclass import check_classification_targets


class OneNearestNeighbor(ClassifierMixin, BaseEstimator):
    """OneNearestNeighbor classifier.

    Predicts, for each sample, the label of the closest training sample
    according to the Euclidean distance.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The class labels seen during `fit`.
    n_features_in_ : int
        Number of features seen during `fit`.
    X_train_ : ndarray of shape (n_samples, n_features)
        The training samples, stored to compute distances at predict time.
    y_train_ : ndarray of shape (n_samples,)
        The labels of the training samples.
    """

    def __init__(self):  # noqa: D107
        pass

    def fit(self, X, y):
        """Fit the classifier by memorizing the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training samples.
        y : array-like of shape (n_samples,)
            The target labels.

        Returns
        -------
        self : OneNearestNeighbor
            The fitted classifier.
        """
        # validate_data checks X and y and sets n_features_in_
        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_ = np.unique(y)

        self.X_train_ = X
        self.y_train_ = y
        return self

    def predict(self, X):
        """Predict the label of each sample with its nearest neighbor.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The samples to classify.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The label of the closest training sample for each sample in X.
        """
        check_is_fitted(self)
        # reset=False checks that X has the same number of features as in fit
        X = validate_data(self, X, reset=False)

        # distances[i, k] = Euclidean distance between X[i] and X_train_[k]
        diff = X[:, np.newaxis, :] - self.X_train_[np.newaxis, :, :]
        distances = np.sqrt(np.sum(diff ** 2, axis=2))
        nearest = np.argmin(distances, axis=1)

        y_pred = self.y_train_[nearest]
        return y_pred

    def score(self, X, y):
        """Return the accuracy of the classifier on the given data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The test samples.
        y : array-like of shape (n_samples,)
            The true labels of X.

        Returns
        -------
        score : float
            Fraction of samples in X that are correctly classified.
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == np.asarray(y))
