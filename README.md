# Deep Learning ANN Experiments

Five hands-on experiments with Artificial Neural Networks (ANNs) built in **TensorFlow / Keras**. They cover image classification, text classification, regression, multiclass classification, and a study of underfitting vs. overfitting. Each experiment is a self-contained Jupyter notebook with code, outputs and a short observation and conclusion.

> Originally developed as lab work for the Deep Learning course at VIT Bhopal University, and kept here as a personal learning project.

## Experiments

| # | Experiment | Task | Dataset | Notebook |
|:-:|------------|------|---------|----------|
| 1 | Handwritten Digit Recognition | Multiclass classification (10 classes) | MNIST | [Open in Colab](https://colab.research.google.com/github/<your-username>/deep-learning-ann-experiments/blob/main/notebooks/01_mnist_digit_recognition.ipynb) |
| 2 | SMS Spam Classification | Binary text classification (TF-IDF) | SMS Spam Collection | [Open in Colab](https://colab.research.google.com/github/<your-username>/deep-learning-ann-experiments/blob/main/notebooks/02_sms_spam_classification.ipynb) |
| 3 | House Price Prediction | Regression | California Housing | [Open in Colab](https://colab.research.google.com/github/<your-username>/deep-learning-ann-experiments/blob/main/notebooks/03_california_house_price_regression.ipynb) |
| 4 | Iris Flower Classification | Multiclass classification (3 classes) | Iris | [Open in Colab](https://colab.research.google.com/github/<your-username>/deep-learning-ann-experiments/blob/main/notebooks/04_iris_flower_classification.ipynb) |
| 5 | Underfitting vs. Overfitting | Effect of depth, width, learning rate, epochs and dropout | Breast Cancer Wisconsin | [Open in Colab](https://colab.research.google.com/github/<your-username>/deep-learning-ann-experiments/blob/main/notebooks/05_underfitting_vs_overfitting.ipynb) |

## Results at a Glance

| # | Model | Key results |
|:-:|-------|-------------|
| 1 | 784 → Dense(112) → Dense(56) → Softmax(10) | **97.78%** test accuracy |
| 2 | 2200 → Dense(72) → Dropout(0.25) → Dense(28) → Sigmoid | **97.96%** accuracy, **97.93%** precision, **86.59%** recall (spam class) |
| 3 | 8 → Dense(84) → Dense(42) → Dense(18) → Linear(1) | MAE **0.3584**, RMSE **0.5219** (target in $100,000s) |
| 4 | 4 → Dense(24) → Dense(14) → Softmax(3) | **91.67%** test accuracy (36 test samples) |
| 5 | Three configurations (A, B, C) | Test accuracy **35.71%** (underfit), **96.83%** (balanced), **96.03%** (overfit) |

All hidden layers use ReLU and all models are trained with Adam. Full architectures, hyperparameters and outputs are in each notebook.

## Sample Outputs

### Lab 1: MNIST digit predictions (true vs. predicted labels)

![MNIST predictions](images/01_mnist_predictions.png)

### Lab 2: SMS spam confusion matrix (test set)

<p align="center"><img src="images/02_spam_confusion_matrix.png" alt="Spam confusion matrix" width="420"></p>

### Lab 3: Actual vs. predicted house prices (first 300 test samples)

<p align="center"><img src="images/03_house_price_actual_vs_predicted.png" alt="Actual vs predicted house prices" width="460"></p>

### Lab 4: Iris classification report (text output, no plot)

```
Iris Classification Accuracy: 91.67%

              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        12
  versicolor       0.91      0.83      0.87        12
   virginica       0.85      0.92      0.88        12

    accuracy                           0.92        36
   macro avg       0.92      0.92      0.92        36
weighted avg       0.92      0.92      0.92        36
```

### Lab 5: Accuracy and loss curves for the underfit, balanced and overfit models

![Accuracy and loss curves](images/05_accuracy_loss_curves.png)

## Key Takeaways

- **Lab 1:** validation loss is lowest around epoch 5 and then rises slightly, which is mild overfitting. Early stopping or dropout would be a natural next step. A CNN would usually do better on images than this flattened-pixel ANN.
- **Lab 2:** precision is high (3 false alarms out of 1,062 legitimate messages), but 22 of 164 spam messages were missed. Tuning the decision threshold or using class weights could improve recall.
- **Lab 3:** typical error is about $36,000, with larger errors at higher prices. Tree-based models are often strong on tabular data like this, so they would be a good baseline to compare against.
- **Lab 4:** all errors are between versicolor and virginica, which overlap in feature space. With only 36 test samples the accuracy is approximate, and cross-validation would give a more reliable estimate.
- **Lab 5:** the underfit model (tiny network, very small learning rate) performs worse than always predicting the majority class. The overfit model reaches 0.0000 training loss but a validation loss of 0.4763, while the balanced model with dropout has the lowest validation loss (0.0759). The test set doubles as validation data in this notebook, and each configuration was run once, so the comparison is indicative rather than rigorous.

## Reproducibility

Every notebook sets `SEED = 151` for TensorFlow, NumPy and the train–test splits, so runs are repeatable in a similar environment. Results can still differ slightly across library versions and hardware, and a different seed will give slightly different numbers.

## Datasets

Everything is loaded programmatically, so no manual downloads are needed:

| # | How it is loaded |
|:-:|------------------|
| 1 | `tf.keras.datasets.mnist.load_data()` |
| 2 | `pd.read_table(url)` reads the SMS Spam Collection TSV from its public URL (needs internet) |
| 3 | `sklearn.datasets.fetch_california_housing()` (downloaded on first use and cached) |
| 4 | `sklearn.datasets.load_iris()` (bundled with scikit-learn) |
| 5 | `sklearn.datasets.load_breast_cancer()` (bundled with scikit-learn) |

## Getting Started

**Google Colab (easiest):** click an "Open in Colab" link in the table above and choose *Runtime → Run all*. No GPU is needed.

**Locally:**

```bash
git clone https://github.com/aryankumarrai/deep-learning-ann-experiments.git
cd deep-learning-ann-experiments

python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
jupyter notebook notebooks/
```

## Repository Structure

```
deep-learning-ann-experiments/
├── notebooks/
│   ├── 01_mnist_digit_recognition.ipynb
│   ├── 02_sms_spam_classification.ipynb
│   ├── 03_california_house_price_regression.ipynb
│   ├── 04_iris_flower_classification.ipynb
│   └── 05_underfitting_vs_overfitting.ipynb
├── images/                     # plots shown in this README
├── report/
│   └── 24BAI10151.docx   # formal write-up of all five experiments
├── requirements.txt
└── README.md
```

## Tech Stack

Python 3 · TensorFlow / Keras · scikit-learn · NumPy · pandas · Matplotlib · seaborn · Google Colab

## Author

**Aryan Kumar Rai**
B.Tech CSE (AI & ML), VIT Bhopal University
Portfolio: [aryankumarrai.github.io/Portfolio](https://aryankumarrai.github.io/Portfolio/)
