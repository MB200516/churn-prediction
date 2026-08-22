# Customer Churn Prediction and Risk Dashboard

Predicts the likelihood that a telecom customer will cancel their subscription, based on tenure, billing, and contract details. Built with a logistic regression classifier and deployed through an interactive Streamlit dashboard.

## Project Structure

```
customer-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## Setup

1. Install dependencies:
```
pip install -r requirements.txt
```

2. Download the dataset:
Search Kaggle for "Telco Customer Churn" and download `WA_Fn-UseC_-Telco-Customer-Churn.csv`. Place it inside the `data/` folder.

3. Train the model:
```
python train_model.py
```
This prints accuracy, precision, recall, and a confusion matrix, and saves `model.pkl`, `encoders.pkl`, and `columns.pkl` in the project root.

4. Run the dashboard:
```
streamlit run app.py
```

## Method

Categorical fields were label-encoded and rows with missing values were removed. A logistic regression classifier was trained on an 80/20 train-test split. Logistic regression was chosen because it outputs a probability rather than a hard label, which fits a risk-scoring use case better than a binary classifier.

## Evaluation

The model was evaluated using accuracy, precision, and recall rather than accuracy alone, since churn datasets are commonly imbalanced and precision/recall give a clearer picture of how well the model identifies customers likely to leave.

## Deployment

The app can be deployed on Streamlit Community Cloud by connecting this repository and setting `app.py` as the main file. `model.pkl`, `encoders.pkl`, and `columns.pkl` must be committed to the repository alongside the code.
