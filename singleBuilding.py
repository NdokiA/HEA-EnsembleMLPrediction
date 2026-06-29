#model: KNN, SVR, XGB, ANN
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor 
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold, cross_validate, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from skopt import BayesSearchCV
from skopt.space import Integer, Real

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

import itertools
import numpy as np 
import pandas as pd
import os

def build_knn():
    knn = KNeighborsRegressor()
    param_grid = {
           'n_neighbors': range(1, 5),
            'weights': ['uniform', 'distance'],
            'algorithm' : ['auto', 'ball_tree', 'kd_tree', 'brute'],
            'leaf_size' : range(20,41),
            'p': [1, 2, 3, 4],
            'metric': ['euclidean', 'manhattan', 'minkowski', 'cosine']
        } 
    return knn, param_grid

def build_svr():
    svr = SVR()
    param_grid = [
        {'kernel': ['linear'], 'C': [0.01, 0.1, 1, 10, 100, 1000]},
        {'kernel': ['poly'], 'C': [0.01, 0.1, 1, 10, 100, 1000], 'degree': [2, 3, 4, 5]},
        {'kernel': ['rbf'], 'C': [0.01, 0.1, 1, 10, 100, 1000], 'gamma': [0.01, 0.1, 1, 10]},
        {'kernel': ['sigmoid'], 'C': [0.01, 0.1, 1, 10, 100, 1000], 'gamma': [0.01, 0.1, 1, 10]}
    ]
    return svr, param_grid

def build_xgb(random_state=0):
    xgb = XGBRegressor(random_state=random_state, n_jobs=-1)
    search_spaces = {
        'max_depth': Integer(3, 10),
        'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
        'n_estimators': Integer(100, 1000),
        'min_child_weight': Integer(1, 10),
        'gamma': Real(1e-3, 1.0, prior='log-uniform'),
        'subsample': Real(0.6, 1.0),
        'colsample_bytree': Real(0.6, 1.0),
        'reg_alpha': Real(1e-4, 1.0, prior='log-uniform'),
        'reg_lambda': Real(1e-4, 10.0, prior='log-uniform'),
    }
    return xgb, search_spaces

def build_ann(random_state=0):
    layer_options = [64, 128, 256, 512]
    #MLP Regressor only works with fixed architecture, so that's that
    architectures = []
    for n_layers in range(1,4):
        architectures.extend(itertools.product(
            layer_options, repeat = n_layers
        ))
    #Number of combinations: 4+16+64 = 84
    
    ann = MLPRegressor(random_state=random_state, max_iter=1000,
                       early_stopping=True)
    param_grid = {
        'hidden_layer_sizes': [(64,), (128,), (256,),
                               (128, 64), (256, 128), (256, 128, 64)],
        'alpha': [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        'learning_rate_init': [1e-2, 1e-3, 1e-4],
        'solver': ['adam', 'sgd']
    }

    return ann, param_grid

################################################################################
class singlemodelBuilder():
    def __init__(self, X, y, model_type, random_state=0):
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.param_grid = None

        self.X = X
        self.y = y

        if model_type == 'knn':
            self.model, self.param_grid = build_knn()
        elif model_type == 'svr':
            self.model, self.param_grid = build_svr()
        elif model_type == 'xgb':
            self.model, self.param_grid = build_xgb(random_state=random_state)
        elif model_type == 'ann':
            self.model, self.param_grid = build_ann(random_state=random_state)
    
    def _make_estimator(self):
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', self.model)
        ])

        if self.model_type == 'ann':
            estimator = TransformedTargetRegressor(
                regressor=pipeline,
                transformer=StandardScaler()
            )
            prefix = 'regressor__model__'
        else:
            estimator = pipeline
            prefix = 'model__'

        if isinstance(self.param_grid, list):
            param_grid = [{f'{prefix}{k}': v for k, v in d.items()}
                        for d in self.param_grid]
        else:
            param_grid = {f'{prefix}{k}': v for k, v in self.param_grid.items()}

        return estimator, param_grid

    def hypertuning(self, cv=5, scoring='r2', n_iter=50, verbose=0):
        self.kf = KFold(n_splits = cv, shuffle=True, random_state = self.random_state)
        estimator, param_grid = self._make_estimator()

        if self.model_type in ('knn', 'svr', 'ann'):
            self.search = GridSearchCV(
                estimator, param_grid,
                scoring=scoring, cv = self.kf, 
                n_jobs = -1, verbose = verbose
            )
        else:
            self.search= BayesSearchCV(
                estimator, param_grid,
                n_iter = n_iter, scoring = scoring, cv=self.kf,
                random_state = self.random_state, n_jobs = -1, verbose = verbose
            )

        self.search.fit(self.X, self.y)
        self.final_param = self.search.best_params_
        self.best_estimator = self.search.best_estimator_
        return self.search.best_params_
    
    def get_cv_stats(self):
        scorers = {'r2': 'r2',
                'mse': 'neg_mean_squared_error',
                'mae': 'neg_mean_absolute_error'}

        cv_scores = cross_validate(self.best_estimator, self.X, self.y,
                                cv=self.kf, scoring=scorers, n_jobs=-1)

        self.cv_results_ = {
            'r2':  cv_scores['test_r2'],
            'rmse': (-cv_scores['test_mse'])**(1/2),
            'mae': -cv_scores['test_mae'],
        }

        return {
            'best_params': self.final_param,
            'per_fold': self.cv_results_,
            'mean': {k: np.mean(v) for k, v in self.cv_results_.items()},
            'std':  {k: np.std(v)  for k, v in self.cv_results_.items()},
        }

    def get_cv_prediction(self):
        oof_pred = cross_val_predict(self.best_estimator, self.X, self.y,
                                     cv = self.kf, n_jobs = -1)
        y_true = np.asarray(self.y).ravel()
        df = pd.DataFrame({
            'y_true': y_true,
            'prediction': oof_pred
        })

        return df
    
    def evaluate_custom(self, params, cv=5):
        self.kf = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)

        estimator, _ = self._make_estimator()
        estimator.set_params(**params)

        self.best_estimator = estimator
        self.final_param = params

        scorers = {'r2': 'r2',
                'mse': 'neg_mean_squared_error',
                'mae': 'neg_mean_absolute_error'}
        cv_scores = cross_validate(estimator, self.X, self.y,
                                cv=self.kf, scoring=scorers, n_jobs=-1)

        self.cv_results_ = {
            'r2':  cv_scores['test_r2'],
            'mse': -cv_scores['test_mse'],
            'mae': -cv_scores['test_mae'],
        }
        return {
            'params': params,
            'per_fold': self.cv_results_,
            'mean': {k: np.mean(v) for k, v in self.cv_results_.items()},
            'std':  {k: np.std(v)  for k, v in self.cv_results_.items()},
        }

    def _fit_estimator(self, params, cv = 5):
        self.kf = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        estimator, _ = self._make_estimator()
        estimator.set_params(**params)

        train_idx, test_idx = next(self.kf.split(self.X, self.y))
        X_train, X_test = self.X.iloc[train_idx], self.X.iloc[test_idx]
        y_train, y_test = self.y.iloc[train_idx], self.y.iloc[test_idx]

        estimator.fit(X_train, y_train)
        return estimator, X_train, X_test, y_test

    def save_stats(self, cv_stats, dir = "results/single"):
        os.makedirs(dir, exist_ok=True)
        df = pd.DataFrame(cv_stats)
        path = f"{dir}/{self.model_type}_single.csv"
        df.to_csv(path)
    
    def save_prediction(self, cv_prediction, dir = "results/single"):
        os.makedirs(dir, exist_ok=True)
        df = pd.DataFrame(cv_prediction)
        path = f"{dir}/{self.model_type}_prediction_single.csv"
        df.to_csv(path)
    
'''        
df = pd.read_excel('dataset/dataset.xlsx')
X = df.drop(columns = ['HV'])
y = df['HV']

modeltypes = ['xgb']
for type in modeltypes:
    print(f"Start Training Model: {type}")
    mb = singlemodelBuilder(X, y, type, random_state=0)
    mb.hypertuning()
    stats = mb.get_cv_stats()
    prediction = mb.get_cv_prediction()
    mb.save_stats(stats)
    mb.save_prediction(prediction)
    print(f"Finish Training Model: {type}")
'''

    