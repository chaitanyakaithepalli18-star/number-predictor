"""Data cleaning, validation, and visualization pipeline for MNIST CSV datasets."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
CLEANED_DIR = DATASETS_DIR / "cleaned"
VIZ_DIR = BASE_DIR / "visualizations"


def clean_dataset(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """Validate and clean an MNIST-format DataFrame."""
    initial_rows = len(df)
    report = {"dataset": name, "initial_rows": initial_rows, "columns": df.shape[1]}

    # 1. Standardize column names
    expected_cols = ["label"] + [f"{r}x{c}" for r in range(1, 29) for c in range(1, 29)]
    if list(df.columns) != expected_cols:
        df.columns = expected_cols
        report["columns_standardized"] = True
    else:
        report["columns_standardized"] = False

    # 2. Drop rows with missing values
    missing_cells = int(df.isna().sum().sum())
    report["missing_cells_found"] = missing_cells
    if missing_cells > 0:
        df = df.dropna().reset_index(drop=True)

    # 3. Coerce numeric types & validate label range [0, 9]
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    invalid_labels = int((~df["label"].isin(range(10))).sum())
    report["invalid_labels_removed"] = invalid_labels
    if invalid_labels > 0:
        df = df[df["label"].isin(range(10))].reset_index(drop=True)
    df["label"] = df["label"].astype(np.uint8)

    # 4. Clip pixel values to [0, 255] and cast to uint8
    pixel_cols = expected_cols[1:]
    pixels = df[pixel_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    out_of_range = int(((pixels < 0) | (pixels > 255)).sum().sum())
    report["out_of_range_pixels_clipped"] = out_of_range
    df[pixel_cols] = pixels.clip(0, 255).astype(np.uint8)

    # 5. Remove exact duplicate rows
    dup_count = int(df.duplicated().sum())
    report["duplicates_removed"] = dup_count
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # 6. Remove completely blank images (all-zero pixels)
    blank_count = int((df[pixel_cols].sum(axis=1) == 0).sum())
    report["blank_images_removed"] = blank_count
    if blank_count > 0:
        df = df[df[pixel_cols].sum(axis=1) > 0].reset_index(drop=True)

    report["final_rows"] = len(df)
    report["zero_variance_pixels"] = int((df[pixel_cols].std(axis=0) == 0).sum())
    return df, report


def plot_class_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Path:
    """Plot digit class counts and proportions for train and test sets."""
    train_counts = train_df["label"].value_counts().sort_index()
    test_counts = test_df["label"].value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    palette = sns.color_palette("tab10", 10)

    for ax, counts, title in [
        (axes[0], train_counts, f"Training Set (n={len(train_df):,})"),
        (axes[1], test_counts, f"Test Set (n={len(test_df):,})"),
    ]:
        bars = ax.bar(counts.index, counts.values, color=palette, edgecolor="black", linewidth=0.6)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Digit Label", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_xticks(range(10))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        total = counts.sum()
        for bar, val in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total * 0.002,
                f"{val:,}\n({val / total:.1%})",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylim(0, counts.max() * 1.15)

    fig.suptitle("MNIST Digit Class Distribution (Cleaned)", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = VIZ_DIR / "class_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sample_digits(train_df: pd.DataFrame, seed: int = 42) -> Path:
    """Plot a 10x10 grid with 10 random samples per digit."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(10, 10, figsize=(10, 10))

    for digit in range(10):
        subset = train_df[train_df["label"] == digit].iloc[:, 1:].to_numpy()
        indices = rng.choice(len(subset), size=10, replace=False)
        for col_idx, row_idx in enumerate(indices):
            ax = axes[digit, col_idx]
            ax.imshow(subset[row_idx].reshape(28, 28), cmap="gray_r")
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(str(digit), fontsize=12, fontweight="bold", rotation=0, labelpad=12, va="center")

    fig.suptitle("Random Sample Digits from Training Set (10 per Class)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_path = VIZ_DIR / "sample_digits.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_average_digits(train_df: pd.DataFrame) -> Path:
    """Plot the mean 28x28 image for each digit class."""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for digit, ax in enumerate(axes.flat):
        mean_img = train_df[train_df["label"] == digit].iloc[:, 1:].mean(axis=0).to_numpy().reshape(28, 28)
        im = ax.imshow(mean_img, cmap="inferno", vmin=0, vmax=255)
        ax.set_title(f"Digit {digit}", fontsize=12, fontweight="bold")
        ax.axis("off")

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Mean Pixel Intensity (0–255)")
    fig.suptitle("Average Digit Appearance Across Training Set", fontsize=14, fontweight="bold", y=0.98)
    plt.subplots_adjust(right=0.9, wspace=0.15, hspace=0.25)
    out_path = VIZ_DIR / "average_digits.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pixel_stats(train_df: pd.DataFrame) -> Path:
    """Plot pixel intensity distribution and 28x28 pixel standard deviation map."""
    pixels = train_df.iloc[:, 1:].to_numpy()
    non_zero = pixels[pixels > 0]
    zero_pct = (pixels == 0).mean() * 100
    pixel_std = pixels.std(axis=0).reshape(28, 28)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(non_zero, bins=50, color="#2b6cb0", edgecolor="white", alpha=0.85)
    axes[0].set_title(f"Non-Zero Pixel Intensity Distribution\n({zero_pct:.1f}% of all pixels are 0)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Pixel Intensity (1–255)", fontsize=11)
    axes[0].set_ylabel("Frequency", fontsize=11)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    im = axes[1].imshow(pixel_std, cmap="viridis")
    axes[1].set_title("Pixel Standard Deviation Map (28×28)", fontsize=12, fontweight="bold")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Std Dev")

    fig.suptitle("Pixel Intensity & Spatial Variance Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = VIZ_DIR / "pixel_intensity_and_variance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pca_projection(train_df: pd.DataFrame, sample_size: int = 5000, seed: int = 42) -> Path:
    """Compute 2D PCA using SVD on a stratified sample and plot clusters."""
    sampled = (
        train_df.groupby("label", group_keys=False)
        .apply(lambda g: g.sample(n=sample_size // 10, random_state=seed), include_groups=False)
    )
    labels = train_df.loc[sampled.index, "label"].to_numpy()
    X = sampled.to_numpy(dtype=np.float32) / 255.0
    X_centered = X - X.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(X_centered, full_matrices=False)
    coords = X_centered @ vt[:2].T
    var_explained = (s[:2] ** 2) / np.sum(s ** 2) * 100

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("tab10", 10)
    for digit in range(10):
        mask = labels == digit
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=12,
            alpha=0.65,
            color=palette[digit],
            label=str(digit),
        )

    ax.set_title(f"2D PCA Projection of MNIST Training Sample (n={len(X):,})", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"PC1 ({var_explained[0]:.1f}% variance)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1f}% variance)", fontsize=11)
    ax.legend(title="Digit", markerscale=2, frameon=True, ncol=2)
    ax.grid(linestyle="--", alpha=0.3)
    plt.tight_layout()
    out_path = VIZ_DIR / "pca_projection.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(DATASETS_DIR / "mnist_train.csv")
    test_raw = pd.read_csv(DATASETS_DIR / "mnist_test.csv")

    train_clean, train_report = clean_dataset(train_raw, "mnist_train.csv")
    test_clean, test_report = clean_dataset(test_raw, "mnist_test.csv")

    # Save cleaned CSVs
    train_clean.to_csv(CLEANED_DIR / "mnist_train_cleaned.csv", index=False)
    test_clean.to_csv(CLEANED_DIR / "mnist_test_cleaned.csv", index=False)

    summary = {"train": train_report, "test": test_report}
    (CLEANED_DIR / "cleaning_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate visualizations
    plot_class_distribution(train_clean, test_clean)
    plot_sample_digits(train_clean)
    plot_average_digits(train_clean)
    plot_pixel_stats(train_clean)
    plot_pca_projection(train_clean)

    print("Cleaning Report:")
    print(json.dumps(summary, indent=2))
    print("Visualizations saved to:", VIZ_DIR)


if __name__ == "__main__":
    main()
