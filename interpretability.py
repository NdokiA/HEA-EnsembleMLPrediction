import pandas as pd 
import matplotlib.pyplot as plt
from singleBuilding import singlemodelBuilder
from sklearn.inspection import partial_dependence, permutation_importance
import shap
import os 

def parse_param(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (ValueError, TypeError):
        return v
    
class intepretModel(singlemodelBuilder):
    def __init__(self, X,y, model_type, params, savepath, initial_pred = None, random_state = 0):
        super().__init__(X,y, model_type = model_type, random_state=random_state)
        self.target = "base"
        if initial_pred is not None: 
            self.X = self.X.copy()
            self.X['initial_pred'] = initial_pred
            self.target = "meta"
        
        self.params = params
        self.savepath = savepath
    def run_pfi(self, n_repeats = 10, maxbar = 7):
        estimator, _, _, _ = self._fit_estimator(self.params)
        r = permutation_importance(estimator, self.X, self.y, n_repeats=n_repeats,
                                   random_state=self.random_state,
                                   scoring="r2", n_jobs = -1)
        feature_importance =  pd.Series(data=r.importances_mean, 
                         index=self.X.columns).sort_values(ascending=False)
        self.viz_pfi(feature_importance, maxbar=maxbar)
    
    def viz_pfi(self, feature_importance, maxbar=7):
        
        if len(feature_importance)> maxbar:
            top = feature_importance.iloc[:maxbar]
            others = feature_importance.iloc[maxbar:].sum()

            plot_data = pd.concat([top, pd.Series({"Others": others})])
        else:
            plot_data = feature_importance
        fig, ax = plt.subplots(figsize = (8,6))
        bars = ax.barh(plot_data.index, plot_data, edgecolor = 'k', color = 'white',
                hatch = "////")
        
        offset = plot_data.max() * 0.02
        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + offset,
                bar.get_y() + bar.get_height()/2,
                f"{width:.3f}",
                va="center"
            )

        ax.invert_yaxis()
        ax.set_xlim(0,plot_data.max()*1.2)
        ax.set_xlabel("Mean Permutation Importance")
        ax.set_ylabel("")
        plt.savefig(os.path.join(self.savepath, "pfi.png"), dpi = 300)

   
    def run_shap(self, n_background=100, n_explain=200):
        estimator, X_train, _, _ = self._fit_estimator(self.params)
        feature_names = self.X.columns
        predict_fn = lambda x: estimator.predict(pd.DataFrame(x, columns=feature_names))
        bg = shap.sample(X_train, min(n_background, len(X_train)),
                         random_state=self.random_state)
        X_exp = self.X.iloc[:min(n_explain, len(self.X))]
        explainer = shap.KernelExplainer(predict_fn, bg)
        shap_values = explainer.shap_values(X_exp)

        shap.summary_plot(shap_values, X_exp, feature_names=feature_names, show=False,
                          max_display=10)
        plt.savefig(os.path.join(self.savepath, "shap.png"), dpi=300, bbox_inches="tight")
        plt.close()
        
df = pd.read_excel('dataset/dataset.xlsx')
X = df.drop(columns = ['HV'])
y = df['HV']

model_type = "svr"
params_df = pd.read_csv("resultsSeed0/single/svr_single.csv").reset_index(drop=True)
param_rows = params_df[params_df["best_params"].notna()]
params = {
    k: parse_param(v)
    for k, v in zip(param_rows.iloc[:, 0], param_rows["best_params"])
}

initial_pred = pd.read_csv("resultsSeed0/single/xgb_prediction_single.csv")["prediction"]

#Single Model
path_single = "interpretation/single_svr"
os.makedirs(path_single, exist_ok=True)
knowModel = intepretModel(X, y, model_type, params, savepath=path_single)
knowModel.run_pfi(maxbar=10)
#knowModel.run_shap()

"""
#Double Model
path_double = "interpretation/double_xgbsvr"
os.makedirs(path_double, exist_ok=True)
knowModel = intepretModel(X, y, model_type, params, path_double, initial_pred=initial_pred)
knowModel.run_pfi()

#knowModel.run_shap()
"""