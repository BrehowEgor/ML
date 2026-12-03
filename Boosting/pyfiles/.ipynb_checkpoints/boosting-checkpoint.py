from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.base import BaseEstimator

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
        self.base_model_class = DecisionTreeRegressor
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
        model = DecisionTreeRegressor(**self.base_model_params)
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
        for _ in range(self.n_estimators):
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
            early_stopping_rounds: int = None,
            plot: bool = False,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.base_model_class = DecisionTreeRegressor(max_depth = self.max_depth, min_samples_leaf=self.min_samples_leaf)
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
        model = DecisionTreeRegressor(max_depth = self.max_depth, min_samples_leaf=self.min_samples_leaf)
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
        for _ in range(self.n_estimators):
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
