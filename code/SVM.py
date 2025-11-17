#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVM classification for Raman spectra.
Scatter plots: actual vs predicted volume fraction (English labels).
Compatible RMSE calc and jitter to avoid overplotting.
"""

import os
import warnings
from glob import glob
import numpy as np
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
import joblib
import matplotlib.pyplot as plt


# -------------------------
# Data reading & preprocessing
# -------------------------
def read_csv_file(fp, col_x='Raman Shift', col_y='Raw', header_row_index=14):
    try:
        import pandas as pd
        df = pd.read_csv(fp, skiprows=header_row_index)
    except Exception:
        try:
            import pandas as pd
            df = pd.read_csv(fp, skiprows=header_row_index, engine='python')
        except Exception:
            return None

    cols = [c.strip() for c in df.columns.astype(str)]
    if col_x in cols and col_y in cols:
        return df[col_x].values, df[col_y].values

    cols_low = [c.lower() for c in cols]
    try:
        ix = cols_low.index(col_x.lower())
        iy = cols_low.index(col_y.lower())
        return df.iloc[:, ix].values, df.iloc[:, iy].values
    except ValueError:
        return None


def preprocess_spectrum(y):
    y = np.array(y, dtype=float)
    if y.size < 5:
        return y

    wl = 11
    if wl >= len(y):
        wl = len(y) - 1 if (len(y) - 1) % 2 == 1 else len(y) - 2
        if wl < 3:
            wl = 3

    try:
        y_sg = savgol_filter(y, window_length=wl, polyorder=3)
    except Exception:
        y_sg = y

    return (y_sg - np.mean(y_sg)) / (np.std(y_sg) + 1e-8)


def load_all_data(data_dir):
    import pandas as pd
    spectra = []
    labels = []
    folders = sorted([d for d in os.listdir(data_dir)
                      if os.path.isdir(os.path.join(data_dir, d))])

    if not folders:
        raise ValueError("No subfolders found!")

    for lab in folders:
        folder = os.path.join(data_dir, lab)
        files = glob(os.path.join(folder, "*.csv"))
        for fp in files:
            res = read_csv_file(fp)
            if res is None:
                continue
            _, ys = res
            ys_p = preprocess_spectrum(ys)
            spectra.append(ys_p)
            labels.append(str(lab))

    if len(spectra) == 0:
        raise ValueError("No spectra loaded!")

    lengths = [len(s) for s in spectra]
    if len(set(lengths)) != 1:
        minlen = min(lengths)
        spectra = [s[:minlen] for s in spectra]

    X = np.vstack(spectra)
    y_orig = np.array(labels, dtype=object)
    return X, y_orig


# -------------------------
# Improved scatter: jitter + mean+std, English labels
# -------------------------
def plot_reg_scatter(y_true_orig, y_pred_orig, out_path, title,
                     jitter_frac=0.01, seed=42):
    """
    Plot actual vs predicted volume fraction with jitter to show overlapping samples.
    Labels and legend are in English.
    """
    from matplotlib.lines import Line2D

    # convert to float
    y_true = np.array([float(v) for v in y_true_orig])
    y_pred = np.array([float(v) for v in y_pred_orig])

    classes_sorted = np.sort(np.unique(y_true))
    n_classes = len(classes_sorted)

    # scale for jitter
    global_min = float(min(np.min(y_true), np.min(y_pred)))
    global_max = float(max(np.max(y_true), np.max(y_pred)))
    span = (global_max - global_min) if (global_max - global_min) > 0 else 1.0
    jitter_scale = jitter_frac * span

    rng = np.random.default_rng(seed)

    # color map
    cmap = plt.cm.tab20(np.linspace(0, 1, max(20, n_classes)))
    color_map = {c: cmap[i % cmap.shape[0]] for i, c in enumerate(classes_sorted)}

    plt.figure(figsize=(7, 6))

    # plot individual points with horizontal jitter
    for c in classes_sorted:
        mask = (y_true == c)
        if mask.sum() == 0:
            continue
        x_vals = y_true[mask].astype(float)
        y_vals = y_pred[mask].astype(float)
        x_jitter = rng.normal(loc=0.0, scale=jitter_scale, size=x_vals.shape)
        x_plot = x_vals + x_jitter
        plt.scatter(
            x_plot, y_vals,
            s=30,
            alpha=0.7,
            color=color_map[c],
            edgecolors='black',
            linewidth=0.5
        )

    # plot class mean points and std error bars
    for c in classes_sorted:
        mask = (y_true == c)
        if mask.sum() == 0:
            continue
        x_mean = float(c)
        y_vals = y_pred[mask].astype(float)
        y_mean = y_vals.mean()
        y_std = y_vals.std(ddof=0)
        plt.scatter([x_mean], [y_mean], s=140, color=color_map[c],
                    edgecolors='black', linewidth=0.9, zorder=5)
        plt.errorbar([x_mean], [y_mean], yerr=[y_std], fmt='none',
                     ecolor='black', elinewidth=1.2, capsize=4, zorder=4)

    # 45-degree reference line
    plt.plot([global_min, global_max], [global_min, global_max], 'k--', label='LRE (y=x)')

    # metrics
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    txt_x = global_min + 0.02 * span
    txt_y = global_max - 0.08 * span
    plt.text(txt_x, txt_y, f"R²={r2:.5f}\nRMSE={rmse:.5f}", fontsize=12, verticalalignment='top')

    # English axis labels and title
    plt.xlabel("Actual volume fraction", fontsize=13)
    plt.ylabel("Predicted volume fraction", fontsize=13)
    plt.title(title, fontsize=14)

    # right-side vertical legend (volume fractions)
    handles = [Line2D([0], [0], marker='o', linestyle='',
                      markerfacecolor=color_map[c], markeredgecolor='black',
                      markersize=9, label=f"{c:.2f}") for c in classes_sorted]
    plt.legend(handles=handles, title="Volume fraction", bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)

    plt.xlim(global_min - 0.03 * span, global_max + 0.03 * span)
    plt.ylim(global_min - 0.03 * span, global_max + 0.03 * span)

    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# -------------------------
# Kernel selection
# -------------------------
def select_best_svm_all_kernels(X_train, y_train, X_val, y_val, runs=20):
    kernels = ["linear", "rbf", "poly", "sigmoid"]
    best_acc = -1
    best_model = None
    best_kernel = None

    for kernel in kernels:
        local_best = -1
        local_best_model = None
        print(f"Testing kernel: {kernel}")

        for seed in range(1, runs + 1):
            model = SVC(kernel=kernel, probability=True, random_state=seed)
            model.fit(X_train, y_train)
            acc = accuracy_score(y_val, model.predict(X_val))
            if acc > local_best:
                local_best = acc
                local_best_model = model

        print(f"  Best val acc = {local_best:.4f}")
        if local_best > best_acc:
            best_acc = local_best
            best_model = local_best_model
            best_kernel = kernel

    print(f"\nSelected kernel: {best_kernel}, val acc={best_acc:.4f}")
    return best_model, best_acc, best_kernel


# -------------------------
# Main program
# -------------------------
def main(data_dir):
    print("Loading data...")
    X_raw, y_orig = load_all_data(data_dir)

    # standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    # label encoding for SVM
    le = LabelEncoder()
    y_enc = le.fit_transform(y_orig)
    class_names = le.classes_.tolist()

    # split by indices
    idx = np.arange(len(y_enc))
    idx_trainval, idx_test = train_test_split(idx, test_size=0.2,
                                              stratify=y_enc, random_state=42)
    idx_train, idx_val = train_test_split(idx_trainval, test_size=0.2,
                                          stratify=y_enc[idx_trainval], random_state=42)

    X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
    y_train, y_val, y_test = y_enc[idx_train], y_enc[idx_val], y_enc[idx_test]

    y_train_orig = y_orig[idx_train]
    y_val_orig = y_orig[idx_val]
    y_test_orig = y_orig[idx_test]

    # select best SVM kernel
    best_svm, best_acc, best_kernel = select_best_svm_all_kernels(
        X_train, y_train, X_val, y_val, runs=20
    )

    os.makedirs("outputs", exist_ok=True)
    joblib.dump(best_svm, "outputs/best_svm.pkl")

    # predictions (inverse to original folder-name strings)
    y_train_pred = le.inverse_transform(best_svm.predict(X_train))
    y_val_pred = le.inverse_transform(best_svm.predict(X_val))
    y_test_pred = le.inverse_transform(best_svm.predict(X_test))

    # plot three English-labeled scatter plots
    plot_reg_scatter(y_train_orig, y_train_pred, "outputs/train_reg_scatter.png", "Training set predictions")
    plot_reg_scatter(y_val_orig, y_val_pred, "outputs/val_reg_scatter.png", "Validation set predictions")
    plot_reg_scatter(y_test_orig, y_test_pred, "outputs/test_reg_scatter.png", "Test set predictions")

    print("All scatter plots saved in outputs/.")


if __name__ == "__main__":
    data_dir = r"D:/ZHR/2025年/GLY"   # change to your path
    os.makedirs("outputs", exist_ok=True)
    main(data_dir)
