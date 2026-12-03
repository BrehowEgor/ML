from __future__ import annotations

from collections import defaultdict
from tqdm.notebook import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.base import BaseEstimator

class ObliviousDecisionTreeRegressor(BaseEstimator):

    def __init__(
        self,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        candidate_batch_size=256
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.candidate_batch_size = candidate_batch_size



    @staticmethod
    def _sse(count, sum_y, sum_y2):
        return sum_y2 - sum_y ** 2 / np.maximum(count, 1)


    def _get_leaf_statistics(self, y, leaf_indices):

        n_leaves = leaf_indices.max() + 1

        counts = np.bincount(
            leaf_indices,
            minlength=n_leaves
        )

        sums = np.bincount(
            leaf_indices,
            weights=y,
            minlength=n_leaves
        )

        sums2 = np.bincount(
            leaf_indices,
            weights=y ** 2,
            minlength=n_leaves
        )

        return counts, sums, sums2

    def _evaluate_candidates(
        self,
        y,
        leaf_indices,
        left_masks,
        total_stats
    ):

        total_count, total_sum, total_sum2 = total_stats

        n_candidates = len(left_masks)
        n_leaves = len(total_count)

        # Индекс группы: кандидат * число листьев + номер листа.
        group_ids = (
            np.arange(n_candidates)[:, None] * n_leaves
            + leaf_indices[None, :]
        )

        left_count = np.bincount(
            group_ids[left_masks],
            minlength=n_candidates * n_leaves
        ).reshape(n_candidates, n_leaves)

        left_sum = np.bincount(
            group_ids[left_masks],
            weights=np.broadcast_to(y, left_masks.shape)[left_masks],
            minlength=n_candidates * n_leaves
        ).reshape(n_candidates, n_leaves)

        left_sum2 = np.bincount(
            group_ids[left_masks],
            weights=np.broadcast_to(y ** 2, left_masks.shape)[left_masks],
            minlength=n_candidates * n_leaves
        ).reshape(n_candidates, n_leaves)

        right_count = total_count - left_count
        right_sum = total_sum - left_sum
        right_sum2 = total_sum2 - left_sum2

        scores = (
            self._sse(left_count, left_sum, left_sum2).sum(axis=1)
            + self._sse(right_count, right_sum, right_sum2).sum(axis=1)
        ) / len(y)

        valid = (
            (left_count >= self.min_samples_leaf)
            & (right_count >= self.min_samples_leaf)
            & (total_count >= self.min_samples_split)
        ).all(axis=1)

        scores[~valid] = np.inf

        return scores

    def _find_best_split(self, X, y, leaf_indices):

        total_stats = self._get_leaf_statistics(
            y, leaf_indices
        )

        counts, sums, sums2 = total_stats

        best_score = (
            self._sse(counts, sums, sums2).sum() / len(y)
        )

        best_split = None

        for feature in range(X.shape[1]):

            values = X[:, feature]

            unique_values = np.unique(values)

            if len(unique_values) < 2:
                continue

            thresholds = (
                (unique_values[:-1]+ unique_values[1:]) / 2
            )

            # Проверяем пороги пакетами.
            for start in range(
                0, len(thresholds), self.candidate_batch_size
            ):

                batch = thresholds[
                    start:start + self.candidate_batch_size
                ]

                left_masks = (values[None, :] <= batch[:, None])

                scores = self._evaluate_candidates(
                    y,
                    leaf_indices,
                    left_masks,
                    total_stats
                )

                idx = np.argmin(scores)

                if scores[idx] < best_score - 1e-12:

                    best_score = scores[idx]

                    best_split = {
                        "feature": feature,
                        "threshold": batch[idx]
                    }

        return best_split, best_score

    

    @staticmethod
    def _update_leaf_indices(X, leaf_indices, split):

        values = X[:, split["feature"]]

        go_left = (values <= split["threshold"])

        return 2 * leaf_indices + (~go_left).astype(int)

   

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        self.n_features_in_ = X.shape[1]

        self.splits_ = []
        self.feature_importances_ = np.zeros(self.n_features_in_)

        leaf_indices = np.zeros(len(y), dtype=int)

        depth_limit = (
            self.max_depth
            if self.max_depth is not None
            else len(y) - 1
        )

        for _ in range(depth_limit):

            split, new_score = self._find_best_split(
                X, y, leaf_indices
            )

            if split is None:
                break

            counts, sums, sums2 = self._get_leaf_statistics(
                y, leaf_indices
            )

            old_score = self._sse(
                counts, sums, sums2
            ).sum() / len(y)

            self.splits_.append(split)

            leaf_indices = self._update_leaf_indices(
                X, leaf_indices, split
            )

            self.feature_importances_[split["feature"]] += (
                old_score - new_score
            )

        self.depth_ = len(self.splits_)
        self.n_leaves_ = 2 ** self.depth_

        counts, sums, _ = self._get_leaf_statistics(
            y, leaf_indices
        )

        self.leaf_values_ = sums / counts
        return self

    

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        leaf_indices = np.zeros(len(X), dtype=int)

        for split in self.splits_:
            leaf_indices = self._update_leaf_indices(
                X, leaf_indices, split
            )

        return self.leaf_values_[leaf_indices]


def score(clf, x, y):
    return roc_auc_score(y == 1, clf.predict_proba(x)[:, 1])


class Boosting:

    def __init__(
            self,
            base_model_params: dict = None,
            n_estimators: int = 10,
            learning_rate: float = 0.1,
            subsample: float = 0.3,
            early_stopping_rounds: int = None,
            plot: bool = False,
    ):
        self.base_model_class = ObliviousDecisionTreeRegressor
        self.base_model_params: dict = {} if base_model_params is None else base_model_params

        self.n_estimators: int = n_estimators

        self.models: list = []
        self.gammas: list = []

        self.learning_rate: float = learning_rate
        self.subsample: float = subsample

        self.early_stopping_rounds: int = early_stopping_rounds
        if early_stopping_rounds is not None:
            self.validation_loss = np.full(self.early_stopping_rounds, np.inf)
        self.plot: bool = plot

        self.history = defaultdict(list)

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: -y * self.sigmoid(-y * z)

    def fit_new_base_model(self, x, y, predictions):
        idx = np.random.choice(list(range(x.shape[0])), size = round(self.subsample*x.shape[0]))
        X_train = x.iloc[idx]
        y_train = y[idx]
        model = ObliviousDecisionTreeRegressor(**self.base_model_params)
        model.fit(X_train, y_train)
        self.models.append(model)
        new_predictions = self.learning_rate*model.predict(x)
        gamma = self.find_optimal_gamma(y, predictions, new_predictions)
        self.gammas.append(gamma)
        return self

    def fit(self, x_train, y_train, x_valid, y_valid):
        """
        :param x_train: features array (train set)
        :param y_train: targets array (train set)
        :param x_valid: features array (validation set)
        :param y_valid: targets array (validation set)
        """
        train_predictions = np.zeros(y_train.shape[0])
        valid_predictions = np.zeros(y_valid.shape[0])
        loss_on_train = []
        loss_on_valid = []
        for _ in tqdm(range(self.n_estimators)):
            self.fit_new_base_model(x_train, -self.loss_derivative(y_train, train_predictions), train_predictions)
            train_predictions += self.learning_rate*self.gammas[-1]*self.models[-1].predict(x_train)
            valid_predictions += self.learning_rate*self.gammas[-1]*self.models[-1].predict(x_valid)
            loss_on_train.append(self.loss_fn(y_train, train_predictions))
            loss_on_valid.append(self.loss_fn(y_valid, valid_predictions))
            
            if self.early_stopping_rounds is not None:
                best_loss = float('inf')
                best_iter = self.n_estimators
                if loss_on_valid[-1]<best_loss:
                    best_loss = loss_on_valid[-1]
                    best_iter = _
                    round_with_impr = 0
                else:
                    round_with_impr+=1
                if round_with_impr>self.early_stopping_rounds:
                    self.models = self.models[:best_iter+1]
                    self.gammas = self.gammas[:best_iter+1]
                    break
                    
        if self.plot:
            plt.plot(range(1, len(loss_on_valid) + 1), loss_on_valid)
            plt.title('Loss on Valid')
            plt.xlabel('iterations')
            plt.ylabel('Loss')
            plt.show()
        return self

    def predict_proba(self, x):
        pred = np.zeros(x.shape[0])
        for gamma, model in zip(self.gammas, self.models):
            pred+=self.learning_rate*gamma*model.predict(x)
        return np.array([np.ones(x.shape[0])-self.sigmoid(pred), self.sigmoid(pred)]).T

    def find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]

        return gammas[np.argmin(losses)]

    def score(self, x, y):
        return score(self, x, y)

    @property
    def feature_importances_(self):
        importances = np.array([m.feature_importances_ for m in self.models])
        mean_importances = importances.mean(axis=0)
        return mean_importances / mean_importances.sum()


class Boosting_for_Optuna(BaseEstimator):

    def __init__(
            self,
            base_model_params: dict = None,
            n_estimators: int = 10,
            learning_rate: float = 0.1,
            subsample: float = 0.3,
            max_depth = 6,
            min_samples_leaf = 1,
            min_samples_split = 2,
            early_stopping_rounds: int = None,
            plot: bool = False,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.base_model_class = ObliviousDecisionTreeRegressor(max_depth = self.max_depth, min_samples_leaf=self.min_samples_leaf, min_samples_split=self.min_samples_split)
        self.base_model_params: dict = {} if base_model_params is None else base_model_params

        self.n_estimators: int = n_estimators

        self.models: list = []
        self.gammas: list = []

        self.learning_rate: float = learning_rate
        self.subsample: float = subsample

        self.early_stopping_rounds: int = early_stopping_rounds
        if early_stopping_rounds is not None:
            self.validation_loss = np.full(self.early_stopping_rounds, np.inf)
        self.plot: bool = plot

        self.history = defaultdict(list)

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: -y * self.sigmoid(-y * z)

    def fit_new_base_model(self, x, y, predictions):
        idx = np.random.choice(list(range(x.shape[0])), size = round(self.subsample*x.shape[0]))
        X_train = x.iloc[idx]
        y_train = y[idx]
        model = ObliviousDecisionTreeRegressor(max_depth = self.max_depth, min_samples_leaf=self.min_samples_leaf, min_samples_split=self.min_samples_split)
        model.fit(X_train, y_train)
        self.models.append(model)
        new_predictions = self.learning_rate*model.predict(x)
        gamma = self.find_optimal_gamma(y, predictions, new_predictions)
        self.gammas.append(gamma)
        return self

    def fit(self, x_train, y_train):
        """
        :param x_train: features array (train set)
        :param y_train: targets array (train set)
        :param x_valid: features array (validation set)
        :param y_valid: targets array (validation set)
        """
        train_predictions = np.zeros(y_train.shape[0])
        #valid_predictions = np.zeros(y_valid.shape[0])
        loss_on_train = []
        #loss_on_valid = []
        for _ in tqdm(range(self.n_estimators)):
            self.fit_new_base_model(x_train, -self.loss_derivative(y_train, train_predictions), train_predictions)
            train_predictions += self.learning_rate*self.gammas[-1]*self.models[-1].predict(x_train)
            #valid_predictions += self.learning_rate*self.gammas[-1]*self.models[-1].predict(x_valid)
            loss_on_train.append(self.loss_fn(y_train, train_predictions))
            #loss_on_valid.append(self.loss_fn(y_valid, valid_predictions))
            
            if self.early_stopping_rounds is not None:
                best_loss = float('inf')
                best_iter = self.n_estimators
                if loss_on_valid[-1]<best_loss:
                    best_loss = loss_on_valid[-1]
                    best_iter = _
                    round_with_impr = 0
                else:
                    round_with_impr+=1
                if round_with_impr>self.early_stopping_rounds:
                    self.models = self.models[:best_iter+1]
                    self.gammas = self.gammas[:best_iter+1]
                    break
                    
        if self.plot:
            plt.plot(range(1, len(loss_on_valid) + 1), loss_on_valid)
            plt.title('Loss on Valid')
            plt.xlabel('iterations')
            plt.ylabel('Loss')
            plt.show()
        return self

    def predict_proba(self, x):
        pred = np.zeros(x.shape[0])
        for gamma, model in zip(self.gammas, self.models):
            pred+=self.learning_rate*gamma*model.predict(x)
        return np.array([np.ones(x.shape[0])-self.sigmoid(pred), self.sigmoid(pred)]).T

    def find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]

        return gammas[np.argmin(losses)]

    def score(self, x, y):
        return score(self, x, y)

    @property
    def feature_importances_(self):
        importances = np.array([m.feature_importances_ for m in self.models])
        mean_importances = importances.mean(axis=0)
        return mean_importances / mean_importances.sum()
