#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raman Spectra Classification using KNN (with RMSE & R² added)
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)
import joblib
import matplotlib.pyplot as plt


# ------------------ Utility Functions ------------------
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
        for fp in files:
            res = read_csv_file(fp)
            if res is None:
                continue
            _, ys = res
            ys_p = preprocess_spectrum(ys)
            spectra.append(ys_p)
            labels.append(int(lab))
    return np.vstack(spectra), np.array(labels)


# ----------------- KNN selection -------------------
def select_best_knn(X_train, y_train, X_val, y_val, k_values=[1, 3, 5, 7, 9, 11, 13, 15]):
    best_model, best_acc, best_k = None, -1, None
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        print(f"k={k} -> Validation Accuracy={acc:.4f}")
        if acc > best_acc:
            best_acc, best_model, best_k = acc, model, k
    print(f"\nBest K = {best_k}")
    return best_model, best_acc, best_k


# ----------------- Classification Metrics -------------------
def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1_score": f1}


# ----------------- Added: RMSE & R² -------------------
def compute_reg_metrics(y_true, y_pred):
    """Compute RMSE & R² even for classification labels"""
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return rmse, r2


# ----------------- Plotting Functions -------------------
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


def plot_roc_curve_multiclass(model, X, y, out_path, title):
    classes = sorted(np.unique(y))
    y_bin = label_binarize(y, classes=classes)
    y_score = model.predict_proba(X)
    plt.figure(figsize=(8, 6))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"Class {cls} (AUC={roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ----------------- Main Pipeline -------------------
def main(data_dir):
    print("Loading spectra...")
    X_raw, y = load_all_data(data_dir)
    print(f"Loaded {len(y)} spectra, shape = {X_raw.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_pca, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, stratify=y_trainval, random_state=42
    )

    best_knn, best_acc, best_k = select_best_knn(X_train, y_train, X_val, y_val)
    joblib.dump(best_knn, "models/knn_best.pkl")
    print("Model saved.")

    # ---------------- Predictions ----------------
    y_train_pred = best_knn.predict(X_train)
    y_val_pred = best_knn.predict(X_val)
    y_test_pred = best_knn.predict(X_test)

    # ---------------- Output RMSE & R² ----------------
    print("\n===== RMSE & R2 =====")
    print(f"Train     RMSE={compute_reg_metrics(y_train, y_train_pred)[0]:.4f}, "
          f"R2={compute_reg_metrics(y_train, y_train_pred)[1]:.4f}")
    print(f"Validation RMSE={compute_reg_metrics(y_val, y_val_pred)[0]:.4f}, "
          f"R2={compute_reg_metrics(y_val, y_val_pred)[1]:.4f}")
    print(f"Test      RMSE={compute_reg_metrics(y_test, y_test_pred)[0]:.4f}, "
          f"R2={compute_reg_metrics(y_test, y_test_pred)[1]:.4f}")

    # ---------------- Classification metrics ----------------
    print("\nValidation Metrics:")
    for k, v in compute_metrics(y_val, y_val_pred).items():
        print(f"{k}: {v:.4f}")

    print("\nTest Metrics:")
    for k, v in compute_metrics(y_test, y_test_pred).items():
        print(f"{k}: {v:.4f}")

    # ---------------- Confusion matrix ----------------
    class_labels = sorted(np.unique(y))
    plot_confusion_matrix(y_val, y_val_pred, class_labels,
                          "outputs/knn_val_confusion_matrix.png",
                          "Validation Set Confusion Matrix")
    plot_confusion_matrix(y_test, y_test_pred, class_labels,
                          "outputs/knn_test_confusion_matrix.png",
                          "Test Set Confusion Matrix")

    # ---------------- ROC curves ----------------
    plot_roc_curve_multiclass(best_knn, X_val, y_val,
                              "outputs/knn_val_ROC.png", "Validation ROC (OvR)")
    plot_roc_curve_multiclass(best_knn, X_test, y_test,
                              "outputs/knn_test_ROC.png", "Test ROC (OvR)")


if __name__ == "__main__":
    data_dir = r"D:/ZHR/2025年/GLY"
    main(data_dir)
