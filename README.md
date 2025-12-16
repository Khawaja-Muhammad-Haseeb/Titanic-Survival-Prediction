# Titanic Survival Prediction

This small project demonstrates a logistic regression model trained on the Titanic dataset to predict passenger survival. The logistic model in `model.py` is implemented from scratch (no scikit-learn classifier is used) to show how training, gradients, and prediction work under the hood.

## Contents
- `Titanic.ipynb` — notebook for data exploration, preprocessing, training and evaluation
- `model.py` — a concise from-scratch logistic regression implementation (weights, bias, sigmoid, gradient descent)
- `Titanic-Dataset.csv` — original dataset

## Quick start
Open `Titanic.ipynb` and run cells top-to-bottom to reproduce preprocessing, training, and evaluation.

## Notes
- The model is built from scratch for educational purposes; `model.py` computes gradients and updates weights using gradient descent rather than using a pre-built estimator.
- The notebook includes basic preprocessing: encoding categorical features, imputing missing values, and a simple feature for family size.
- Evaluation cells show classification metrics, confusion matrix, ROC/AUC, and the model weights are saved to `logistic_model.pkl`.


