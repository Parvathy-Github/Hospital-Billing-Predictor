# --- custom transformers used when saving the model ---
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class DateToLengthOfStay(BaseEstimator, TransformerMixin):
    def __init__(self, admit_col="Date of Admission", discharge_col="Discharge Date"):
        self.admit_col = admit_col
        self.discharge_col = discharge_col
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X[self.admit_col] = pd.to_datetime(X[self.admit_col])
        X[self.discharge_col] = pd.to_datetime(X[self.discharge_col])
        X["Length_of_Stay"] = (X[self.discharge_col] - X[self.admit_col]).dt.days
        return X.drop(columns=[self.admit_col, self.discharge_col])

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols):
        self.cols = cols
        self.maps_ = {}
    def fit(self, X, y=None):
        X = X.copy()
        for c in self.cols:
            if c in X.columns:
                self.maps_[c] = X[c].value_counts()
        return self
    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            if c in X.columns:
                X[c + "_freq"] = X[c].map(self.maps_[c]).fillna(0).astype(float)
                X = X.drop(columns=[c])
        return X

class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, cols):
        self.cols = cols
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        to_drop = [c for c in self.cols if c in X.columns]
        return X.drop(columns=to_drop)
