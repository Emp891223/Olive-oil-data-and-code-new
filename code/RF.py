import os
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from itertools import cycle
import warnings
warnings.filterwarnings('ignore')

class RamanDataProcessor:
    def __init__(self, base_folder='GLY'):
        self.base_folder = base_folder
        self.data = []
        self.labels = []
        self.file_paths = []

    def load_and_preprocess_data(self):
        print("Start loading and preprocessing data...")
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
                            raw_data = df['Raw'].values
                            smoothed = savgol_filter(raw_data, window_length=11, polyorder=3)
                            normalized = StandardScaler().fit_transform(smoothed.reshape(-1, 1)).flatten()

                            self.data.append(normalized)
                            self.labels.append(label)
                            self.file_paths.append(file_path)

                    except Exception as e:
                        print(f"Error processing file {file_path}: {e}")
                        continue

        self.data = np.array(self.data)
        self.labels = np.array(self.labels)
        print(f"Data loaded. Total samples: {len(self.data)}")

    def perform_pca(self, n_components=3):
        print("Performing PCA...")
        self.pca = PCA(n_components=n_components)
        self.pca_data = self.pca.fit_transform(self.data)
        print("PCA done.")

    def split_data(self):
        print("Splitting dataset...")
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            self.pca_data, self.labels, test_size=0.2, random_state=42, stratify=self.labels)

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp)

        print(f"Train: {len(self.X_train)}, Validation: {len(self.X_val)}, Test: {len(self.X_test)}")

    def train_rf_models(self, tree_list=[10, 50, 100, 200, 300, 500]):
        print("Training Random Forest models with different tree counts...")
        best_acc = 0
        best_model = None
        best_val_pred = None

        for n_trees in tree_list:
            rf = RandomForestClassifier(n_estimators=n_trees, random_state=42)
            rf.fit(self.X_train, self.y_train)
            val_pred = rf.predict(self.X_val)
            acc = accuracy_score(self.y_val, val_pred)

            print(f"n_estimators={n_trees} -> Validation accuracy={acc:.4f}")

            if acc > best_acc:
                best_acc = acc
                best_model = rf
                best_val_pred = val_pred

        self.best_model = best_model
        self.best_val_pred = best_val_pred

        if best_model is not None:
            print(f"Best model: n_estimators={best_model.n_estimators}, Validation accuracy={best_acc:.4f}")
        else:
            print("No model was trained successfully.")

    # -----------------------
    # Added RMSE & R2
    # -----------------------
    def compute_rmse_r2(self, y_true, y_pred, name):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        print(f"{name} - RMSE: {rmse:.4f}, R²: {r2:.4f}")
        return rmse, r2

    # -----------------------
    # Train Set Evaluation
    # -----------------------
    def evaluate_train_set(self):
        print("\nTrain set evaluation:")
        y_pred = self.best_model.predict(self.X_train)

        print(f"Accuracy: {accuracy_score(self.y_train, y_pred):.4f}")
        print(f"Precision: {precision_score(self.y_train, y_pred, average='weighted'):.4f}")
        print(f"Recall: {recall_score(self.y_train, y_pred, average='weighted'):.4f}")
        print(f"F1 Score: {f1_score(self.y_train, y_pred, average='weighted'):.4f}")

        # RMSE / R²
        self.compute_rmse_r2(self.y_train, y_pred, "Train Set")

        self.plot_confusion_matrix(self.y_train, y_pred, "Train Set Confusion Matrix")
        self.plot_roc_curve(self.X_train, self.y_train, "Train Set ROC Curve")

    # -----------------------
    # Validation Set Evaluation
    # -----------------------
    def evaluate_validation_set(self):
        print("\nValidation set evaluation:")
        y_pred = self.best_val_pred

        print(f"Accuracy: {accuracy_score(self.y_val, y_pred):.4f}")
        print(f"Precision: {precision_score(self.y_val, y_pred, average='weighted'):.4f}")
        print(f"Recall: {recall_score(self.y_val, y_pred, average='weighted'):.4f}")
        print(f"F1 Score: {f1_score(self.y_val, y_pred, average='weighted'):.4f}")

        # RMSE / R²
        self.compute_rmse_r2(self.y_val, y_pred, "Validation Set")

        self.plot_confusion_matrix(self.y_val, y_pred, "Validation Set Confusion Matrix")
        self.plot_roc_curve(self.X_val, self.y_val, "Validation Set ROC Curve")

    # -----------------------
    # Test Set Evaluation
    # -----------------------
    def evaluate_test_set(self):
        print("\nTest set evaluation:")
        y_pred = self.best_model.predict(self.X_test)

        print(f"Accuracy: {accuracy_score(self.y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(self.y_test, y_pred, average='weighted'):.4f}")
        print(f"Recall: {recall_score(self.y_test, y_pred, average='weighted'):.4f}")
        print(f"F1 Score: {f1_score(self.y_test, y_pred, average='weighted'):.4f}")

        # RMSE / R²
        self.compute_rmse_r2(self.y_test, y_pred, "Test Set")

        self.plot_confusion_matrix(self.y_test, y_pred, "Test Set Confusion Matrix")
        self.plot_roc_curve(self.X_test, self.y_test, "Test Set ROC Curve")

    # -----------------------
    # Plotting
    # -----------------------
    def plot_confusion_matrix(self, y_true, y_pred, title):
        cm = confusion_matrix(y_true, y_pred)
        classes = np.unique(y_true)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=classes, yticklabels=classes)
        plt.title(title)
        plt.xlabel('Predicted label')
        plt.ylabel('True label')
        plt.tight_layout()
        plt.show()

    def plot_roc_curve(self, X, y_true, title):
        classes = np.unique(self.labels)
        y_bin = label_binarize(y_true, classes=classes)
        n_classes = y_bin.shape[1]

        if not hasattr(self.best_model, "predict_proba"):
            print("Model does not support predict_proba, skipping ROC curve.")
            return

        y_score = self.best_model.predict_proba(X)

        fpr, tpr, roc_auc = {}, {}, {}

        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        colors = cycle(plt.cm.tab10.colors)

        plt.figure(figsize=(8, 6))
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], lw=2,
                     label=f"Class {classes[i]} (AUC={roc_auc[i]:.2f})")

        plt.plot([0, 1], [0, 1], 'k--')
        plt.title(title)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

    def save_model(self, filename='best_rf_model.pkl'):
        joblib.dump(self.best_model, filename)
        print(f"Best model saved to: {filename}")

    def run_complete_analysis(self):
        self.load_and_preprocess_data()
        if len(self.data) == 0:
            print("No valid data found. Please check the path.")
            return

        self.perform_pca(n_components=3)
        self.split_data()
        self.train_rf_models()

        # Add RMSE/R2 for all three sets
        self.evaluate_train_set()
        self.evaluate_validation_set()
        self.evaluate_test_set()

        self.save_model()


if __name__ == "__main__":
    processor = RamanDataProcessor('D:/ZHR/2025年/GLY')
    processor.run_complete_analysis()
