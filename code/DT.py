#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raman Spectra Classification using Decision Tree (PCA + Confusion Matrix + ROC + RMSE/R2)
"""

import os
import warnings
from glob import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, auc, mean_squared_error, r2_score
)
from sklearn.multiclass import OneVsRestClassifier
import joblib
import matplotlib.pyplot as plt
from itertools import cycle


# ---------- Step 1: Read and preprocess ----------
def read_csv_file(fp, col_x='Raman Shift', col_y='Raw', header_row_index=14):
    try:
        df = pd.read_csv(fp, skiprows=header_row_index)
    except Exception:
        try:
            df = pd.read_csv(fp, skiprows=header_row_index, engine='python')
        except Exception as e2:
            warnings.warn(f"Cannot read file {fp}: {e2}")
            return None

    if col_x in df.columns and col_y in df.columns:
        return df[col_x].values, df[col_y].values

    cols = [c.strip().lower() for c in df.columns.astype(str)]
    try:
        ix = cols.index(col_x.lower())
        iy = cols.index(col_y.lower())
        return df.iloc[:, ix].values, df.iloc[:, iy].values
    except ValueError:
        warnings.warn(f"File {fp} missing columns '{col_x}' or '{col_y}'")
        return None


def preprocess_spectrum(y):
    try:
        y_sg = savgol_filter(y, window_length=11, polyorder=3)
    except Exception:
        y_sg = np.array(y, dtype=float)
    return (y_sg - np.mean(y_sg)) / (np.std(y_sg) + 1e-8)


def load_all_data(data_dir):
    spectra, labels = [], []
    for lab in sorted(os.listdir(data_dir)):
        sub = os.path.join(data_dir, lab)
        if not os.path.isdir(sub):
            continue
        files = glob(os.path.join(sub, "*.csv"))
        if len(files) == 0:
            warnings.warn(f"No CSV found in {sub}")
            continue
        for fp in files:
            res = read_csv_file(fp)
            if res is None:
                continue
            _, ys = res
            ys_p = preprocess_spectrum(ys)
            spectra.append(ys_p)
            labels.append(int(lab))
    if len(spectra) == 0:
        raise ValueError(f"No valid spectra in {data_dir}")
    return np.vstack(spectra), np.array(labels)


# ---------- Step 2: Train and evaluate ----------
def select_best_dt(X_train, y_train, X_val, y_val, runs=50):
    best_model, best_acc = None, -1
    for seed in range(1, runs + 1):
        model = DecisionTreeClassifier(random_state=seed)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        if acc > best_acc:
            best_acc, best_model = acc, model
    return best_model, best_acc


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1_score": f1}


# ===== 修复：兼容不同版本 sklearn 的 RMSE 计算 =====
def compute_regression_metrics(y_true, y_pred):
    """
    计算 RMSE 和 R^2。
    兼容老版本 sklearn（不支持 mean_squared_error(..., squared=False)）
    """
    try:
        # 在较新版本 sklearn 上，这种写法直接返回 RMSE
        rmse = mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        # 老版本不支持 squared 参数，先计算 MSE 再开根号
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
    # r2_score 在几乎所有版本都可用
    r2 = r2_score(y_true, y_pred)
    return rmse, r2


def plot_confusion_matrix(y_true, y_pred, class_labels, out_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues", interpolation='nearest')
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    tick_marks = np.arange(len(class_labels))
    plt.xticks(tick_marks, class_labels)
    plt.yticks(tick_marks, class_labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha='center', va='center')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return cm


def plot_roc_curve(model, X, y, class_labels, out_path, title):
    y_bin = label_binarize(y, classes=class_labels)
    n_classes = y_bin.shape[1]
    classifier = OneVsRestClassifier(model)
    y_score = classifier.fit(X, y).predict_proba(X)

    fpr, tpr, roc_auc = dict(), dict(), dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(8, 6))
    colors = cycle(plt.cm.tab10.colors)
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f"Class {class_labels[i]} (AUC={roc_auc[i]:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ---------- Step 3: Main pipeline ----------
def main(data_dir):
    print("Loading spectra...")
    X_raw, y = load_all_data(data_dir)
    print(f"Loaded {len(y)} spectra, shape = {X_raw.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    os.makedirs("outputs", exist_ok=True)

    # Split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_pca, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, stratify=y_trainval, random_state=42
    )

    best_dt, best_acc = select_best_dt(X_train, y_train, X_val, y_val)
    print(f"\nBest validation accuracy (during selection): {best_acc:.4f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_dt, "models/dt_best.pkl")

    # ---- Train Set ----
    y_train_pred = best_dt.predict(X_train)
    train_rmse, train_r2 = compute_regression_metrics(y_train, y_train_pred)

    # ---- Validation ----
    y_val_pred = best_dt.predict(X_val)
    val_metrics = compute_metrics(y_val, y_val_pred)
    val_rmse, val_r2 = compute_regression_metrics(y_val, y_val_pred)

    # ---- Test ----
    y_test_pred = best_dt.predict(X_test)
    test_metrics = compute_metrics(y_test, y_test_pred)
    test_rmse, test_r2 = compute_regression_metrics(y_test, y_test_pred)

    # ---- Print all metrics ----
    print("\n================ RMSE & R2 =================")
    print(f"Train RMSE: {train_rmse:.4f}, R2: {train_r2:.4f}")
    print(f"Validation RMSE: {val_rmse:.4f}, R2: {val_r2:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}, R2: {test_r2:.4f}")

    print("\nValidation Set Metrics:")
    for k, v in val_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\nTest Set Metrics:")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    class_labels = sorted(np.unique(y))

    plot_confusion_matrix(y_val, y_val_pred, class_labels, "outputs/dt_val_confusion.png",
                          "Decision Tree Confusion Matrix (Validation Set)")
    plot_confusion_matrix(y_test, y_test_pred, class_labels, "outputs/dt_test_confusion.png",
                          "Decision Tree Confusion Matrix (Test Set)")

    plot_roc_curve(best_dt, X_val, y_val, class_labels, "outputs/dt_val_roc.png",
                   "ROC Curve (Validation Set)")
    plot_roc_curve(best_dt, X_test, y_test, class_labels, "outputs/dt_test_roc.png",
                   "ROC Curve (Test Set)")

    df_compare = pd.DataFrame({"True": y_test, "Predicted": y_test_pred})
    df_compare.to_csv("outputs/dt_predictions_vs_true.csv", index=False)
    print("Saved test prediction comparison table: outputs/dt_predictions_vs_true.csv")


if __name__ == "__main__":
    data_dir = r"D:/ZHR/2025年/GLY"
    main(data_dir)
