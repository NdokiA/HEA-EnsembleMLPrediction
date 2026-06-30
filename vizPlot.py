import os 
import pandas as pd 
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from brokenaxes import brokenaxes
from scipy.stats import gaussian_kde

import matplotlib.pyplot as plt 
from matplotlib.ticker import AutoMinorLocator 

def distribution_kde(df, column_name, bins=20, bw=0.3):
    data = df[column_name]
    # Histogram (counts)
    counts, edges, _ = plt.hist(
        data,
        bins=bins,
        density=False,
        alpha=0.4,
        edgecolor='black'
    )

    # KDE with adjustable sensitivity
    kde = gaussian_kde(data, bw_method=bw)

    x = np.linspace(data.min(), data.max(), 500)

    # Convert density -> counts
    bin_width = edges[1] - edges[0]
    y = kde(x) * len(data) * bin_width

    plt.plot(x, y, lw=2)

    plt.xlabel(column_name)
    plt.ylabel("Count")
    plt.title("Histogram with KDE")
    plt.grid(alpha=0.3)

    plt.show()

def parity_plot(csv_path, model, filename):
    df = pd.read_csv(csv_path)
    y_true, y_pred = df["y_true"], df["prediction"]
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)

    textstr = (
    "{}".format(model.replace("_", "-")).upper()+"\n"
    f"R² score : {r2:.2f}\n"
    f"MAE       : {mae:.2f}\n"
    f"RMSE      : {rmse:.2f}"
    )
    fig, ax = plt.subplots(figsize = (6,5))

    ax.scatter(y_true.to_numpy(), y_pred.to_numpy(), color='k', alpha = 0.9)
    ax.plot([0, max(y_true)+10], [0, max(y_true)+10], 'k--', lw=1.5)
    ax.grid()

    ax.set_xlabel("Actual Hardness Value", fontsize=14)
    ax.set_ylabel("Predicted Hardness Value", fontsize=14)

    #Tick styling
    ax.tick_params(
        direction="in",
        top=True,
        right=True,
        length = 6, 
        width = 1.2,
        labelsize = 12
    )

    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    ax.tick_params(which='minor',
                direction='in',
                top=True,
                right=True,
                length=3)

    ax.set_xlim(0, max(y_true)+10)
    ax.set_ylim(0, max(y_true)+10)
    # Thicker border
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    ax.text(
        0.05, 0.95,
        textstr,
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment='top',
        bbox=dict(
            boxstyle='round',
            facecolor='white',
            alpha=0.8,
            edgecolor='black'
        )
    )
    plt.tight_layout()
    plt.savefig(filename, dpi=300)

def kfoldplot_single(csv_path, models, filename, target = 'r2', single = True):
    evaluation_stats = {}
    for model in models:
        df = pd.read_csv(os.path.join(csv_path, f'{model}_single.csv'))
        per_fold = df['per_fold'].iloc[-3:].reset_index(drop=True)

        evaluation_stat = {
        'r2': np.fromstring(per_fold[0].strip('[]'), sep=' '),
        'rmse': np.fromstring(per_fold[1].strip('[]'), sep=' '),
        'mae': np.fromstring(per_fold[2].strip('[]'), sep=' ')
        }

        evaluation_stats[model] = evaluation_stat
    
    fig, ax = plt.subplots(figsize = (6,4))
    cmap = plt.get_cmap("tab10")
    for i, model in enumerate(models):
        x, y = np.arange(1,6), evaluation_stats[model][target]
        ax.plot(x, y, 'o--', color=cmap(i),
            linewidth=1.8,markersize=6,
            label=("-").join(model.split("_")).upper())
    
    ax.grid()
    ax.legend()

    #Tick styling
    ax.tick_params(
        direction="in",
        top=True,
        right=True,
        length = 6, 
        width = 1.2,
        labelsize = 12
    )

    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    ax.tick_params(which='minor',
                direction='in',
                top=True,
                right=True,
                length=3)
    
    ax.set_xlabel("Number of fold")
    if target == "r2":
        target = r"$R^2$"
    ax.set_ylabel(target.upper())

    ax.set_xticks(np.arange(1, 6))
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(0, 1)

    plt.savefig(filename, dpi=300)

def kfoldplot_double(csv_path, models, filename, target='r2', single=True):
    evaluation_stats = {}
    for model in models:
        df = pd.read_csv(os.path.join(csv_path, f'{model}_double.csv'))
        per_fold = df['per_fold'].iloc[-3:].reset_index(drop=True)
        evaluation_stats[model] = {
            'r2': np.fromstring(per_fold[0].strip('[]'), sep=' '),
            'rmse': np.fromstring(per_fold[1].strip('[]'), sep=' '),
            'mae': np.fromstring(per_fold[2].strip('[]'), sep=' ')
        }

    fig, ax = plt.subplots(figsize=(6, 4))
    cmap = plt.get_cmap("tab10")

    for i, model in enumerate(models):
        x, y = np.arange(1, 6), evaluation_stats[model][target]
        ax.plot(x, y, 'o--', color=cmap(i),
                linewidth=1.8, markersize=6,
                label=model.replace("_", "-").upper())

    ax.legend()
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="major", direction="in", top=True, right=True,
                   length=6, width=1.2, labelsize=12)
    ax.tick_params(which="minor", direction="in", top=True, right=True,
                   length=3, width=1.0)
    ax.set_xticks(np.arange(1, 6))
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(0.75, 1)
    ax.grid(True)

    ax.set_xlabel("Number of fold")
    ylabel = r"$R^2$" if target == "r2" else target.upper()
    ax.set_ylabel(ylabel)

    plt.savefig(filename, dpi=300, bbox_inches='tight')

df = pd.read_excel('dataset/dataset.xlsx')
distribution_kde(df, "HV")
"""
model = ["svr_svr", "xgb_svr", "ann_svr", "knn_svr"]
os.makedirs("figures/statdouble/svr", exist_ok=True)
csv_path = "resultsSeed0/double/svr/"
targets = ["r2", "rmse", "mae"]
for target in targets:
    filename = f"figures/statdouble/svr/{target}.png"
    kfoldplot_double(csv_path, model, filename, target)
"""

"""
model = ["svr", "xgb", "ann", "knn"]
os.makedirs("figures/statsingle", exist_ok=True)
csv_path = "resultsSeed0/single/"
targets = ["r2", "rmse", "mae"]
for target in targets:
    filename = f"figures/statsingle/{target}.png"
    kfoldplot_single(csv_path, model, filename, target)
"""
'''
#Parity Plot (Double)
target_dir = "figures/doublesvr"
os.makedirs(target_dir, exist_ok = True)
models = ["ann_svr", "xgb_svr", "svr_svr", "knn_svr"]
for model in models:
    
    csv_path = f"resultsSeed0/double/svr/{model}_prediction_double.csv"
    fig_path = os.path.join(target_dir, "{}.png".format(model.replace("_", "-")))
    parity_plot(csv_path, model, fig_path)
'''
