import os
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
    mean_squared_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.multiclass import OneVsRestClassifier
import warnings
warnings.filterwarnings('ignore')


class RamanDataProcessor:
    def __init__(self, base_folder):
        self.base_folder = base_folder
        self.data = []
        self.labels = []
        self.file_paths = []

    def load_data(self):
        print("Loading data...")
        for label in range(11):
            folder_path = os.path.join(self.base_folder, str(label))
            if not os.path.exists(folder_path):
                continue
            for file in os.listdir(folder_path):
                if file.endswith('.csv'):
                    file_path = os.path.join(folder_path, file)
                    try:
                        df = pd.read_csv(file_path, skiprows=14, header=0)
                        if 'Raman Shift' in df.columns and 'Raw' in df.columns:
                            self.data.append(df[['Raman Shift', 'Raw']])
                            self.labels.append(label)
                            self.file_paths.append(file_path)
                    except Exception as e:
                        print(f"Error reading {file_path}: {e}")
        print(f"Loaded {len(self.data)} files.")
        return self.data, self.labels

    def preprocess_data(self, window_length=11, polyorder=3):
        print("Preprocessing data...")
        processed_data = []
        for df in self.data:
            raw_data = df['Raw'].values
            if len(raw_data) > window_length:
                denoised_data = savgol_filter(raw_data, window_length, polyorder)
            else:
                denoised_data = raw_data
            scaler = StandardScaler()
            normalized_data = scaler.fit_transform(denoised_data.reshape(-1, 1)).flatten()
            processed_data.append(normalized_data)
        self.processed_data = np.array(processed_data)
        print(f"Processed data shape: {self.processed_data.shape}")
        return self.processed_data

    def apply_pca(self, n_components=3):
        print("Applying PCA...")
        self.pca = PCA(n_components=n_components)
        self.pca_data = self.pca.fit_transform(self.processed_data)
        print(f"PCA done. Data shape: {self.pca_data.shape}")
        return self.pca_data

    def split_data(self, test_size=0.2, val_ratio=0.2):
        print("Splitting dataset...")
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            self.pca_data, self.labels, test_size=test_size,
            stratify=self.labels, random_state=42
        )
        val_size = val_ratio / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=val_size,
            stratify=y_temp, random_state=42
        )
        print(f"Train: {len(self.X_train)}, Val: {len(self.X_val)}, Test: {len(self.X_test)}")
        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test

    def train_bayesian_model(self, n_iterations=50):
        print("Training Bayesian models...")
        best_accuracy = 0
        best_model = None
        best_val_predictions = None
        for _ in range(n_iterations):
            model = GaussianNB()
            model.fit(self.X_train, self.y_train)
            val_predictions = model.predict(self.X_val)
            val_accuracy = accuracy_score(self.y_val, val_predictions)
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_model = model
                best_val_predictions = val_predictions
        self.best_model = best_model
        self.best_val_predictions = best_val_predictions
        print(f"Best validation accuracy: {best_accuracy:.4f}")
        return best_model

    # ---------------------------
    #  新增：计算 RMSE & R² 的函数
    # ---------------------------
    def compute_regression_metrics(self, y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        return rmse, r2

    def evaluate_validation_set(self):
        print("\nValidation Set Evaluation:")
        val_accuracy = accuracy_score(self.y_val, self.best_val_predictions)
        val_precision = precision_score(self.y_val, self.best_val_predictions, average='weighted', zero_division=0)
        val_recall = recall_score(self.y_val, self.best_val_predictions, average='weighted', zero_division=0)
        val_f1 = f1_score(self.y_val, self.best_val_predictions, average='weighted', zero_division=0)

        # 添加 RMSE 和 R²
        val_rmse, val_r2 = self.compute_regression_metrics(self.y_val, self.best_val_predictions)

        print(f"Accuracy: {val_accuracy:.4f}")
        print(f"Precision: {val_precision:.4f}")
        print(f"Recall: {val_recall:.4f}")
        print(f"F1-score: {val_f1:.4f}")
        print(f"RMSE: {val_rmse:.4f}")
        print(f"R2: {val_r2:.4f}")

        self.plot_confusion_matrix(self.y_val, self.best_val_predictions, "Validation Set Confusion Matrix")
        self.plot_roc_curve(self.X_val, self.y_val, self.best_model, "Validation Set One-vs-Rest ROC Curve")

        return {
            'accuracy': val_accuracy,
            'precision': val_precision,
            'recall': val_recall,
            'f1': val_f1,
            'rmse': val_rmse,
            'r2': val_r2
        }

    def evaluate_test_set(self):
        print("\nTest Set Evaluation:")
        test_predictions = self.best_model.predict(self.X_test)
        test_accuracy = accuracy_score(self.y_test, test_predictions)
        test_precision = precision_score(self.y_test, test_predictions, average='weighted', zero_division=0)
        test_recall = recall_score(self.y_test, test_predictions, average='weighted', zero_division=0)
        test_f1 = f1_score(self.y_test, test_predictions, average='weighted', zero_division=0)

        # 添加 RMSE 和 R²
        test_rmse, test_r2 = self.compute_regression_metrics(self.y_test, test_predictions)

        print(f"Accuracy: {test_accuracy:.4f}")
        print(f"Precision: {test_precision:.4f}")
        print(f"Recall: {test_recall:.4f}")
        print(f"F1-score: {test_f1:.4f}")
        print(f"RMSE: {test_rmse:.4f}")
        print(f"R2: {test_r2:.4f}")

        self.plot_confusion_matrix(self.y_test, test_predictions, "Test Set Confusion Matrix")
        self.plot_roc_curve(self.X_test, self.y_test, self.best_model, "Test Set One-vs-Rest ROC Curve")

        return {
            'accuracy': test_accuracy,
            'precision': test_precision,
            'recall': test_recall,
            'f1': test_f1,
            'rmse': test_rmse,
            'r2': test_r2
        }

    def evaluate_train_set(self):
        print("\nTrain Set Evaluation:")
        train_predictions = self.best_model.predict(self.X_train)

        train_rmse, train_r2 = self.compute_regression_metrics(self.y_train, train_predictions)

        print(f"RMSE: {train_rmse:.4f}")
        print(f"R2: {train_r2:.4f}")

        return {'rmse': train_rmse, 'r2': train_r2}

    def plot_confusion_matrix(self, y_true, y_pred, title):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=sorted(set(y_true)),
                    yticklabels=sorted(set(y_true)))
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(title)
        plt.tight_layout()
        plt.show()

    def plot_roc_curve(self, X, y, model, title):
        print("Plotting One-vs-Rest ROC curve...")
        y_bin = label_binarize(y, classes=np.unique(y))
        n_classes = y_bin.shape[1]
        clf = OneVsRestClassifier(model)
        y_score = clf.fit(self.X_train, self.y_train).predict_proba(X)

        fpr, tpr, roc_auc = {}, {}, {}
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        plt.figure(figsize=(10, 8))
        for i in range(n_classes):
            plt.plot(fpr[i], tpr[i], label=f"Class {i} (AUC = {roc_auc[i]:.2f})")
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(title)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

    def run_full_pipeline(self):
        self.load_data()
        self.preprocess_data()
        self.apply_pca(n_components=3)
        self.split_data()
        self.train_bayesian_model()

        # 三个集合都加入 RMSE & R2
        train_metrics = self.evaluate_train_set()
        val_metrics = self.evaluate_validation_set()
        test_metrics = self.evaluate_test_set()

        return train_metrics, val_metrics, test_metrics


if __name__ == "__main__":
    base_folder = "D:/ZHR/2025年/GLY"  # 修改路径
    processor = RamanDataProcessor(base_folder)
    train_metrics, val_metrics, test_metrics = processor.run_full_pipeline()

    print("\n" + "=" * 50)
    print("Final Results Summary:")
    print("=" * 50)

    print("\nTrain Set Performance:")
    for k, v in train_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\nValidation Set Performance:")
    for k, v in val_metrics.items():   
        print(f"{k}: {v:.4f}")


    print("\nTest Set Performance:")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")
