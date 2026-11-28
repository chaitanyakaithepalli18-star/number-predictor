# Handwritten Digit Predictor (MNIST + MLPClassifier)

An end-to-end machine learning project for cleaning and visualizing the MNIST CSV dataset, training a Scikit-Learn Multi-Layer Perceptron (`MLPClassifier`), and serving an interactive drawing-canvas web app in **Streamlit** (plus a **Flask** alternative).

---

## Project Structure

```text
number-predictor/
├── app.py                              # Flask web server + /predict API
├── clean_and_visualize.py              # Dataset validation, cleaning, and EDA plots
├── requirements.txt                    # Pinned Python dependencies
├── streamlit_app.py                    # Interactive Streamlit web app
├── README.md                           # Project documentation
├── canvas_component/
│   └── index.html                      # Bidirectional HTML5 canvas component for Streamlit
├── templates/
│   └── index.html                      # Frontend UI for the Flask app
├── datasets/
│   ├── mnist_train.csv                 # Raw MNIST training set (60,000 × 785)
│   ├── mnist_test.csv                  # Raw MNIST test set (10,000 × 785)
│   └── cleaned/
│       ├── mnist_train_cleaned.csv     # Validated & uint8-cast training CSV
│       ├── mnist_test_cleaned.csv      # Validated & uint8-cast test CSV
│       └── cleaning_report.json        # JSON summary of cleaning checks
├── model-training/
│   ├── train_mlp.py                    # MLPClassifier training & evaluation script
│   ├── mlp_mnist_model.joblib          # Saved sklearn Pipeline (MinMaxScaler + MLPClassifier)
│   ├── metrics.json                    # Training metadata & per-class metrics
│   ├── classification_report.txt       # Formatted test classification report
│   ├── training_curves.png             # Loss & validation accuracy curves
│   ├── confusion_matrix.png            # 10×10 test set confusion matrix
│   └── sample_predictions.png          # Sample correct & misclassified test digits
└── visualizations/
    ├── class_distribution.png          # Digit counts (0–9) across train & test splits
    ├── sample_digits.png               # 10×10 grid of random digit samples
    ├── average_digits.png              # Mean 28×28 intensity heatmap per digit
    ├── pixel_intensity_and_variance.png# Non-zero pixel histogram & 28×28 std-dev map
    └── pca_projection.png              # 2D PCA projection of a 5,000-sample subset
```

---

## Setup

1. **Navigate to the project directory:**
   ```bash
   cd number-predictor
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Clean & Visualize the Dataset
Validates column names, missing values, label ranges (`0–9`), pixel bounds (`0–255`), exact duplicates, and blank images, then saves cleaned CSVs and exploratory visualizations:

```bash
python clean_and_visualize.py
```

- **Outputs:** `datasets/cleaned/` and `visualizations/`.

### 2. Train the MLPClassifier Model
Trains a Scikit-Learn `Pipeline` (`MinMaxScaler(0.0, 1.0)` → `MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu', solver='adam', batch_size=256, early_stopping=True)`) on the cleaned MNIST dataset:

```bash
python model-training/train_mlp.py
```

- **Observed Performance:**
  - **Train Accuracy:** `99.55%`
  - **Test Accuracy:** `97.97%` (macro F1: `0.9796`)
  - **Convergence:** 17 epochs (`41.52s`) with early stopping
- **Outputs:** `model-training/mlp_mnist_model.joblib`, `metrics.json`, `classification_report.txt`, and evaluation plots.

### 3. Run the Interactive Web App

#### Option A: Streamlit App (Recommended)
```bash
python -m streamlit run streamlit_app.py
```
- **Draw & Predict tab:** Interactive HTML5 canvas (`canvas_component/index.html`) with adjustable brush thickness, **Undo**, **Clear**, and **Predict** controls, a `28×28` normalized input preview, per-digit probability bars (`0–9`), and a recent predictions strip.
- **Model Insights tab:** Displays accuracy/training metrics alongside `training_curves.png`, `confusion_matrix.png`, and `sample_predictions.png`.

#### Option B: Flask App
```bash
python app.py
```
- Serves `templates/index.html` and the `POST /predict` endpoint on `http://127.0.0.1:5000`.

---

## Canvas Preprocessing Pipeline
To match the distribution of MNIST digits, drawn strokes from the canvas are normalized before inference:
1. Decode the base64 PNG to grayscale (`0` background, `255` foreground).
2. Crop to the bounding box of active strokes (`> 15`).
3. Resize proportionally (Lanczos) to fit inside a `20×20` box.
4. Embed into a `28×28` frame and shift by center of mass to `(13.5, 13.5)`.
