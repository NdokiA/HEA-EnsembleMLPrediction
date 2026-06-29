from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor 
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from skopt import BayesSearchCV
from skopt.space import Integer, Real, Categorical

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

import itertools
import numpy as np 
import pandas as pd
import os

import singleBuilding as singB

class stackModelBuilder(singB.singlemodelBuilder):
    def __init__(self, X, y, base_type, meta_type='svr', single_dir="results/single", random_state=0):
        super().__init__(X, y, model_type=meta_type, random_state=random_state)
        self.base_type = base_type
        self.single_dir = single_dir

        y_pred_single = pd.read_csv(f'{single_dir}/{base_type}_prediction_single.csv')['prediction']
        self.X = self.X.copy()
        self.X['initial_pred'] = y_pred_single.values
        
    
    def save_stats(self, cv_stats, dir = "results/double"):
        dir = os.path.join(dir, self.model_type)
        os.makedirs(dir, exist_ok=True)
        df = pd.DataFrame(cv_stats)
        path = f"{dir}/{self.base_type}_{self.model_type}_double.csv"
        df.to_csv(path)
    
    def save_prediction(self, cv_prediction, dir = "results/double"):
        dir = os.path.join(dir, self.model_type)
        os.makedirs(dir, exist_ok=True)
        df = pd.DataFrame(cv_prediction)
        path = f"{dir}/{self.base_type}_{self.model_type}_prediction_double.csv"
        df.to_csv(path)

'''
df = pd.read_excel('dataset/dataset.xlsx')
X = df.drop(columns = ['HV'])
y = df['HV']

basetypes = ['svr', 'knn', 'ann', 'xgb']
metatypes = ['svr','xgb']
for mtype in metatypes:
    print(f"Start Training Meta-Model: {mtype}")
    for btype in basetypes:
        print(f"Start Training Model: {btype}")
        sb = stackModelBuilder(X.copy(), y, base_type=btype , meta_type=mtype, random_state=0)
        sb.hypertuning(verbose=1)
        stats = sb.get_cv_stats()
        prediction = sb.get_cv_prediction()
        sb.save_stats(stats)
        sb.save_prediction(prediction)
        print(f"Finish Training Model: {btype}")
    print(f"Finish Training Meta-Model: {mtype}")
'''