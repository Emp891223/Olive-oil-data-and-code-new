import os
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, mean_squared_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class RamanDataProcessor:
    def __init__(self, root_folder='GLY'):
        self.root_folder = root_folder
        self.data = []
        self.labels = []
        self.file_paths = []

    def load_and_preprocess_data(self):
        """Load and preprocess Raman data"""
        print("Loading and preprocessing data...")

        for label in range(0, 11):
            folder_path = os.path.join(self.root_folder, str(label))
            if not os.path.exists(folder_path):
                print(f"Warning: Folder {folder_path} not found, skipped.")
                continue

            for file_name in os.listdir(folder_path):
                if file_name.endswith('.csv'):
                    file_path = os.path.join(folder_path, file_name)
                    try:
                        df = pd.read_csv(file_path, skiprows=14, encoding='utf-8')
                        if 'Raman Shift' not in df.columns or 'Raw' not in df.columns:
                            print(f"Warning: Missing required columns in {file_path}")
                            continue

                        raw_data = df['Raw'].values
                        smoothed_data = self.sg_denoise(raw_data)
                        normalized_data = self.z_score_normalize(smoothed_data)

                        self.data.append(normalized_data)
                        self.labels.append(label)
                        self.file_paths.append(file_path)
                    except Exception as e:
                        print(f"Error processing {file_path}: {str(e)}")
                        continue

        self.data = np.array(self.data)
        self.labels = np.array(self.labels)
        print(f"Loaded {len(self.data)} samples.")
        print(f"Label distribution: {dict(Counter(self.labels))}")

    def sg_denoise(self, data, window_length=11, polyorder=3):
        """Savitzky-Golay smoothing"""
        if len(data) < window_length:
            window_length = len(data) if len(data) % 2 == 1 else len(data) - 1
            if window_length < 3:
                return data
        return savgol_filter(data, window_length, polyorder)

    def z_score_normalize(self, data):
        """Z-score normalization"""
        return (data - np.mean(data)) / np.std(data)

    def perform_pca(self, n_components=3):
        """PCA dimensionality reduction"""
        print("Performing PCA...")
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(self.data)
        pca = PCA(n_components=n_components)
        pca_data = pca.fit_transform(data_scaled)
        return pca_data, pca, scaler

    def split_data(self, pca_data, test_size=0.2, val_ratio=0.2):
        """Split data into train, validation, and test sets"""
        print("Splitting dataset...")
        X_temp, X_test, y_temp, y_test = train_test_split(
            pca_data, self.labels, test_size=test_size,
            random_state=42, stratify=self.labels
        )
        val_size = val_ratio / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size,
            random_state=42, stratify=y_temp
        )
        print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    def train_lrc_models(self, X_train, X_val, y_train, y_val, n_iterations=50):
        """Train Logistic Regression and select best model"""
        print("Training Logistic Regression models...")
        best_accuracy = 0
        best_model = None
        best_val_predictions = None

        for i in range(n_iterations):
            random_state = 42 + i
            lrc = LogisticRegression(random_state=random_state, max_iter=1000, multi_class='ovr')
            lrc.fit(X_train, y_train)
            val_predictions = lrc.predict(X_val)
            val_accuracy = accuracy_score(y_val, val_predictions)
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_model = lrc
                best_val_predictions = val_predictions

        print(f"Best validation accuracy: {best_accuracy:.4f}")
        return best_model, best_val_predictions

    def calculate_metrics(self, y_true, y_pred, y_prob=None, dataset_name=""):
        """Compute classification + RMSE/R2 metrics"""
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        print(f"\n{dataset_name} metrics:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-score: {f1:.4f}")

        metrics_dict = {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}

        # ------- 新增：RMSE 与 R² -------
        if y_prob is not None:
            y_true_bin = label_binarize(y_true, classes=np.unique(y_true))
            rmse = np.sqrt(mean_squared_error(y_true_bin, y_prob))
            r2 = r2_score(y_true_bin, y_prob)
            print(f"RMSE: {rmse:.4f}")
            print(f"R2: {r2:.4f}")
            metrics_dict['rmse'] = rmse
            metrics_dict['r2'] = r2

        return metrics_dict

    def plot_confusion_matrix(self, y_true, y_pred, labels, title="Confusion Matrix"):
        """Plot confusion matrix in English"""
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels, yticklabels=labels)
        plt.title(title)
        plt.xlabel('Predicted label')
        plt.ylabel('True label')
        plt.tight_layout()
        plt.show()

    def plot_ovr_roc(self, model, X, y, title="One-vs-Rest ROC Curve"):
        """Plot One-vs-Rest ROC curve"""
        n_classes = len(np.unique(y))
        y_bin = label_binarize(y, classes=np.arange(n_classes))
        y_score = model.decision_function(X)

        plt.figure(figsize=(8, 6))
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'Class {i} (AUC = {roc_auc:.3f})')

        plt.plot([0, 1], [0, 1], 'k--', lw=1)
        plt.title(title)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc='lower right', fontsize=9)
        plt.tight_layout()
        plt.show()

    def run_complete_analysis(self):
        """Complete workflow"""
        self.load_and_preprocess_data()
        if len(self.data) == 0:
            print("No valid data found.")
            return

        pca_data, pca, scaler = self.perform_pca(n_components=3)
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(pca_data)

        best_model, best_val_predictions = self.train_lrc_models(X_train, X_val, y_train, y_val)
        
        # ------- 新增：计算三个集合的预测概率 -------
        y_train_prob = best_model.predict_proba(X_train)
        y_val_prob = best_model.predict_proba(X_val)
        y_test_prob = best_model.predict_proba(X_test)
        
        print("\nTraining Set Results:")
        train_predictions = best_model.predict(X_train)
        train_metrics = self.calculate_metrics(y_train, train_predictions, y_train_prob, "Training Set")
        
        print("\nValidation Results:")
        val_metrics = self.calculate_metrics(y_val, best_val_predictions, y_val_prob, "Validation Set")
        self.plot_confusion_matrix(y_val, best_val_predictions, np.unique(self.labels),
                                   "Validation Set Confusion Matrix")
        self.plot_ovr_roc(best_model, X_val, y_val, "Validation Set One-vs-Rest ROC Curve")

        joblib.dump({'model': best_model, 'pca': pca, 'scaler': scaler}, 'best_lrc_model.pkl')
        print("Best model saved as 'best_lrc_model.pkl'")

        print("\nTest Results:")
        test_predictions = best_model.predict(X_test)
        test_metrics = self.calculate_metrics(y_test, test_predictions, y_test_prob, "Test Set")
        self.plot_confusion_matrix(y_test, test_predictions, np.unique(self.labels),
                                   "Test Set Confusion Matrix")
        self.plot_ovr_roc(best_model, X_test, y_test, "Test Set One-vs-Rest ROC Curve")

        return {
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'test_metrics': test_metrics
        }


if __name__ == "__main__":
    processor = RamanDataProcessor('D:/ZHR/2025年/GLY')
    processor.run_complete_analysis()
