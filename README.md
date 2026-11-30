<div align="center">

# 🎗️ Breast Cancer Classification using Machine Learning

**Predicting whether a breast tumor is *benign* or *malignant* with Logistic Regression**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-013243?logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Usage](#-usage)
- [Predictive System](#-predictive-system)
- [Model Performance](#-model-performance)
- [Project Structure](#-project-structure)
- [Future Improvements](#-future-improvements)
- [Contributing](#-contributing)
- [Disclaimer](#-disclaimer)
- [License](#-license)

---

## 🔍 Overview

Breast cancer is one of the most common cancers worldwide, and early, accurate diagnosis significantly improves patient outcomes. This project builds an end-to-end machine learning pipeline that classifies a tumor as **benign (non-cancerous)** or **malignant (cancerous)** from measurable characteristics of cell nuclei.

The model is a **Logistic Regression** classifier, a simple, fast, and highly interpretable algorithm that works very well for binary classification problems like this one.

---

## 📊 Dataset

The project uses the **Breast Cancer Wisconsin (Diagnostic) dataset**, available directly in scikit-learn, so no manual download is needed.

| Property | Details |
|---|---|
| **Samples** | 569 |
| **Features** | 30 numeric features |
| **Target classes** | `0` = Malignant, `1` = Benign |
| **Source** | `sklearn.datasets.load_breast_cancer` |

The 30 features are computed from digitized images of fine needle aspirate (FNA) of breast masses. For each cell nucleus, **10 characteristics** are measured, each reported as **mean**, **standard error**, and **worst** value:

`radius` · `texture` · `perimeter` · `area` · `smoothness` · `compactness` · `concavity` · `concave points` · `symmetry` · `fractal dimension`

---

## 🔄 Project Workflow

```
Data Collection → Pre-processing → Feature/Target Split → Train/Test Split
        → Model Training → Evaluation → Predictive System
```

1. **Data Collection**: Load the Breast Cancer Wisconsin dataset from scikit-learn.
2. **Data Pre-processing**: Convert to a DataFrame, check for missing values, and inspect class distribution.
3. **Feature & Target Separation**: Split input variables (`X`) from the diagnosis label (`Y`).
4. **Data Splitting**: Divide into training and testing sets (stratified) for unbiased evaluation.
5. **Model Training**: Fit a Logistic Regression model on the training data.
6. **Model Evaluation**: Measure performance using accuracy score on both train and test data.
7. **Predictive System**: Predict benign/malignant for new, unseen input.

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| **NumPy** | Numerical operations and array handling |
| **Pandas** | Data loading and manipulation |
| **scikit-learn** | Dataset, train/test split, Logistic Regression, metrics |

---

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/breast-cancer-classification.git
cd breast-cancer-classification
```

**2. (Optional) Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install numpy pandas scikit-learn
```

---

## 🚀 Usage

Here is the complete pipeline in one script:

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Data Collection
data = load_breast_cancer()

# 2. Data Pre-processing
df = pd.DataFrame(data.data, columns=data.feature_names)
df["label"] = data.target
print(df.isnull().sum().sum(), "missing values")
print(df["label"].value_counts())

# 3. Feature & Target Separation
X = df.drop(columns="label", axis=1)
Y = df["label"]

# 4. Data Splitting
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

# 5. Model Training
model = LogisticRegression(max_iter=10000)
model.fit(X_train, Y_train)

# 6. Model Evaluation
train_acc = accuracy_score(Y_train, model.predict(X_train))
test_acc = accuracy_score(Y_test, model.predict(X_test))
print(f"Training accuracy: {train_acc:.4f}")
print(f"Testing accuracy : {test_acc:.4f}")
```

---

## 🧪 Predictive System

Once trained, the model can classify a new tumor from its 30 feature values:

```python
# Example: one sample with 30 features
input_data = (13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781,
              0.1885, 0.05766, 0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146,
              0.02387, 0.01315, 0.0198, 0.0023, 15.11, 19.26, 99.7, 711.2,
              0.144, 0.1773, 0.239, 0.1288, 0.2977, 0.07259)

# Convert to a DataFrame to keep feature names (avoids sklearn warnings)
input_df = pd.DataFrame([input_data], columns=data.feature_names)

prediction = model.predict(input_df)

if prediction[0] == 0:
    print("The tumor is Malignant (Cancerous)")
else:
    print("The tumor is Benign (Non-cancerous)")
```

**Sample output:**

```
The tumor is Benign (Non-cancerous)
```

---

## 📈 Model Performance

The model is evaluated using **accuracy score**, which measures the proportion of correct predictions.

| Dataset | Accuracy |
|---|---|
| Training data | ~95–96% |
| Testing data | ~93–96% |

> 📝 Exact values vary slightly with `random_state` and the split. Replace the above with the numbers from your own run.

Close train and test accuracy indicates the model **generalizes well** without significant overfitting.

---

## 📁 Project Structure

```
breast-cancer-classification/
│
├── breast_cancer_classification.ipynb   # Notebook with full workflow
├── README.md                            # Project documentation
└── requirements.txt                     # Dependencies
```

**requirements.txt**

```
numpy
pandas
scikit-learn
```

---

## 🔮 Future Improvements

- [ ] Add **feature scaling** (`StandardScaler`) and compare results
- [ ] Report **precision, recall, F1-score**, and a **confusion matrix** (recall on malignant cases matters most in medical settings)
- [ ] Apply **cross-validation** and **hyperparameter tuning** (`GridSearchCV`)
- [ ] Compare with other models: SVM, Random Forest, XGBoost, KNN
- [ ] Add **ROC curve / AUC** analysis
- [ ] Visualize **feature importance** and correlations
- [ ] Deploy as a web app using **Streamlit** or **Flask**

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature/your-feature`
3. **Commit** your changes: `git commit -m "Add your feature"`
4. **Push** to the branch: `git push origin feature/your-feature`
5. **Open** a Pull Request

Have an idea or found a bug? Feel free to open an issue.

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. It is **not** a medical diagnostic tool and must not be used to make clinical decisions. Always consult a qualified healthcare professional for medical advice.

---

## 📄 License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.

---

<div align="center">

⭐ If you found this project helpful, consider giving it a star!

</div>
