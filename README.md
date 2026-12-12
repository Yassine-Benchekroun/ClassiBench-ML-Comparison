# ML Comparison Project

This project evaluates and compares different classification algorithms to predict user purchase behavior based on social network advertisement data.

## Project Structure
```text
ML-Comparison-Project/
├── data/               # Datasets (Social_Network_Data.xlsx)
├── src/                # Python scripts for model training (main.py)
├── results/            # Model comparison plot
       └── Result.jpeg
├── .gitignore          # Files Git should ignore
├── README.md           # Summary of model performance
└── requirements.txt    # Python dependencies
```

## Models Evaluated
- **Logistic Regression**: A baseline linear model for binary classification.
- **SVM (Linear Kernel)**: Support Vector Machine with a linear boundary.
- **SVM (Polynomial Kernel)**: SVM using a polynomial kernel to capture non-linear relationships.
- **SVM (RBF Kernel)**: SVM using a Radial Basis Function (Exponential) kernel for complex non-linear boundaries.

## Evaluation Metrics
The models are compared using the following metrics:
- **Accuracy**: Overall correctness of the model.
- **ROC AUC**: Ability of the model to distinguish between classes.
- **F1-Score**: Harmonic mean of Precision and Recall.
- **Sensitivity (Recall)**: Ability to find all positive instances.
- **Specificity**: Ability to find all negative instances.

## Tech stack

Python · scikit-learn · pandas

## How to Run
1. **Clone the repository** (or download the source).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the application**:
   ```bash
   python src/main.py
   ```
---
## Results
For this comparative analysis, models are sorted based on their ROC AUC scores in descending order to highlight the best-performing classifiers.
ROC AUC was selected as the primary metric because it provides a robust measure of the model's discriminative power, remaining unaffected by class imbalance or specific decision thresholds.
![Comparison of SVM and Logistic Regression](./results/Result.jpeg)
