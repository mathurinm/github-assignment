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
from sklearn.utils.validation import check_array
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.validation import validate_data
from sklearn.utils.multiclass import check_classification_targets


class OneNearestNeighbor(ClassifierMixin, BaseEstimator):
    """Classify each sample using its closest training sample.

    Distance is Euclidean. If several training samples are equally close,
    the first one in the training data determines the predicted class.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Distinct class labels.
    n_features_in_ : int
        Number of features per training sample.
    X_ : ndarray of shape (n_samples, n_features)
        Training samples.
    y_ : ndarray of shape (n_samples,)
        Training labels.
    """

    def __init__(self):  # noqa: D107
        pass

    def fit(self, X, y):
        """Store the training samples and their labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training samples.
        y : array-like of shape (n_samples,)
            Class label for each training sample.

        Returns
        -------
        self : OneNearestNeighbor
            Fitted classifier.
        """
        X, y = check_X_y(X, y)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.X_ = X
        self.y_ = y
        return self

    def predict(self, X):
        """Predict the class of each sample using its nearest neighbor.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        check_is_fitted(self)
        X = check_array(X)
        y_pred = np.full(
            shape=len(X),
            fill_value=self.classes_[0],
            dtype=self.classes_.dtype,
        )

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but OneNearestNeighbor "
                f"is expecting {self.n_features_in_} features as input"
            )

        for i, sample in enumerate(X):
            distances = np.linalg.norm(self.X_ - sample, axis=1)
            nearest_index = np.argmin(distances)
            y_pred[i] = self.y_[nearest_index]

        return y_pred

    def score(self, X, y):
        """Compute the fraction of correctly classified samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to evaluate.
        y : array-like of shape (n_samples,)
            True class labels.

        Returns
        -------
        accuracy : float
            Proportion of predictions that match the true labels.
        """
        X, y = check_X_y(X, y)
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y))
