"""Train and evaluate an MLPClassifier on the cleaned MNIST dataset."""

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


MODEL_DIR = Path(__file__).resolve().parent
BASE_DIR = MODEL_DIR.parent
CLEANED_DIR = BASE_DIR / "datasets" / "cleaned"
RAW_DIR = BASE_DIR / "datasets"


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load cleaned MNIST train and test CSVs (falling back to raw if needed)."""
    train_path = CLEANED_DIR / "mnist_train_cleaned.csv"
    test_path = CLEANED_DIR / "mnist_test_cleaned.csv"

    if not train_path.exists() or not test_path.exists():
        train_path = RAW_DIR / "mnist_train.csv"
        test_path = RAW_DIR / "mnist_test.csv"

    print(f"Loading training data from: {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"Loading test data from:     {test_path}")
    test_df = pd.read_csv(test_path)

    X_train = train_df.iloc[:, 1:].to_numpy(dtype=np.float32)
    y_train = train_df.iloc[:, 0].to_numpy(dtype=np.uint8)
    X_test = test_df.iloc[:, 1:].to_numpy(dtype=np.float32)
    y_test = test_df.iloc[:, 0].to_numpy(dtype=np.uint8)
    return X_train, y_train, X_test, y_test


def plot_training_curves(mlp: MLPClassifier, out_path: Path) -> None:
    """Plot training loss curve and validation accuracy curve."""
    epochs = range(1, len(mlp.loss_curve_) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, mlp.loss_curve_, marker="o", markersize=3, color="#2b6cb0", linewidth=2)
    axes[0].set_title("Training Loss Curve", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(linestyle="--", alpha=0.4)

    if getattr(mlp, "validation_scores_", None):
        axes[1].plot(
            range(1, len(mlp.validation_scores_) + 1),
            [s * 100 for s in mlp.validation_scores_],
            marker="o",
            markersize=3,
            color="#2f855a",
            linewidth=2,
        )
        axes[1].set_title("Validation Accuracy Curve", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation Accuracy (%)")
        axes[1].grid(linestyle="--", alpha=0.4)
    else:
        axes[1].axis("off")

    fig.suptitle("MLPClassifier Training History", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, acc: float, out_path: Path) -> None:
    """Plot 10x10 confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=range(10),
        yticklabels=range(10),
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title(f"MNIST Test Confusion Matrix (Accuracy: {acc:.2%})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(
    X_test: np.ndarray, y_test: np.ndarray, y_pred: np.ndarray, out_path: Path, seed: int = 42
) -> None:
    """Plot a 2x5 grid of sample test predictions (including misclassifications if any)."""
    rng = np.random.default_rng(seed)
    correct_idx = np.where(y_test == y_pred)[0]
    wrong_idx = np.where(y_test != y_pred)[0]

    n_wrong = min(5, len(wrong_idx))
    n_correct = 10 - n_wrong
    chosen = np.concatenate([
        rng.choice(correct_idx, size=n_correct, replace=False),
        rng.choice(wrong_idx, size=n_wrong, replace=False) if n_wrong > 0 else np.array([], dtype=int),
    ])

    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for ax, idx in zip(axes.flat, chosen):
        ax.imshow(X_test[idx].reshape(28, 28), cmap="gray_r")
        is_ok = y_test[idx] == y_pred[idx]
        color = "#2f855a" if is_ok else "#c53030"
        ax.set_title(f"True: {y_test[idx]} | Pred: {y_pred[idx]}", color=color, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Sample Test Predictions (Green = Correct, Red = Misclassified)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    X_train, y_train, X_test, y_test = load_data()

    pipeline = Pipeline([
        ("scaler", MinMaxScaler(feature_range=(0.0, 1.0))),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=40,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                random_state=42,
                verbose=True,
            ),
        ),
    ])

    start_time = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start_time

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_acc = float(accuracy_score(y_train, y_train_pred))
    test_acc = float(accuracy_score(y_test, y_test_pred))
    report_dict = classification_report(y_test, y_test_pred, output_dict=True)
    report_text = classification_report(y_test, y_test_pred, digits=4)

    mlp_model: MLPClassifier = pipeline.named_steps["mlp"]

    # Save trained model
    model_path = MODEL_DIR / "mlp_mnist_model.joblib"
    joblib.dump(pipeline, model_path)

    # Save metrics and classification report
    metrics = {
        "model": "MLPClassifier",
        "hidden_layer_sizes": list(mlp_model.hidden_layer_sizes),
        "activation": mlp_model.activation,
        "solver": mlp_model.solver,
        "epochs_completed": int(mlp_model.n_iter_),
        "training_time_seconds": round(train_seconds, 2),
        "train_accuracy": round(train_acc, 6),
        "test_accuracy": round(test_acc, 6),
        "best_validation_score": round(float(mlp_model.best_validation_score_), 6)
        if getattr(mlp_model, "best_validation_score_", None) is not None
        else None,
        "final_loss": round(float(mlp_model.loss_), 6),
        "test_classification_report": report_dict,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (MODEL_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")

    # Generate evaluation plots
    plot_training_curves(mlp_model, MODEL_DIR / "training_curves.png")
    plot_confusion_matrix(y_test, y_test_pred, test_acc, MODEL_DIR / "confusion_matrix.png")
    plot_sample_predictions(X_test, y_test, y_test_pred, MODEL_DIR / "sample_predictions.png")

    print("\n=== Training Complete ===")
    print(f"Epochs:          {mlp_model.n_iter_}")
    print(f"Training time:   {train_seconds:.2f}s")
    print(f"Train accuracy:  {train_acc:.4%}")
    print(f"Test accuracy:   {test_acc:.4%}")
    print(f"Model saved to:  {model_path}")
    print("\nTest Classification Report:\n")
    print(report_text)


if __name__ == "__main__":
    main()
