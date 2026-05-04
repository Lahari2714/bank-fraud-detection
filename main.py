import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report

# load dataset
df = pd.read_csv("creditcard.csv")

# split data
X = df.drop('Class', axis=1)
y = df['Class']

# split first
X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# apply SMOTE ONLY on training data
sm = SMOTE(random_state=42)
X_train, y_train = sm.fit_resample(X_train, y_train)

# train model
model = XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)

# predictions
y_pred = model.predict(X_test)

# evaluation
print(classification_report(y_test, y_pred))
import shap

# create explainer
explainer = shap.Explainer(model)

# get SHAP values
shap_values = explainer(X_test)

# show summary plot
shap.plots.beeswarm(shap_values)

import pickle
pickle.dump(model, open("model.pkl", "wb"))

import numpy as np

# probabilities
y_probs = model.predict_proba(X_test)[:, 1]

# try different threshold (0.3)
threshold = 0.3

# apply threshold
y_pred_custom = (y_probs > threshold).astype(int)

from sklearn.metrics import classification_report
print("Custom Threshold Results:")
print(classification_report(y_test, y_pred_custom))