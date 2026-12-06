"""Stage 4 templates (Prepare the Data). Implement each function, then run: python check.py"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted

from provided import CAT_FEATURES, CLIP_Q, HEAVY_COLS, NUM_FEATURES, NUM_OPTIONS


def null_report(X):
    # CONCEPT: book "Clean the Data". Count missing values per feature before choosing drop / impute.
    # HINT: X.isna().sum(); keep only counts > 0.
    # EXPECTED: Series (index = column, value = count); empty Series when nothing is missing.

    return X.isna().sum()[X.isna().sum() > 0]


def log1p_func(X):
    # CONCEPT: book "Feature Scaling": shrink a heavy right tail with a log before scaling.
    return np.log1p(np.clip(X, 0, None))

class QuantileClipper(BaseEstimator, TransformerMixin):
    # CONCEPT: book "Custom Transformers": a trainable transformer. Learns clip bounds on train only.
    def __init__(self, q=CLIP_Q):
        self.q = q

    def fit(self, X, y=None):
        X = check_array(X)
        self.lo_ = np.quantile(X, self.q[0], axis=0)
        self.hi_ = np.quantile(X, self.q[1], axis=0)    
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)

def build_preprocessor(num_option="standardize"):
    # CONCEPT: book "Transformation Pipelines": one ColumnTransformer for all model inputs, fit on train only.
    # HINT: ValueError if num_option not in NUM_OPTIONS.
    # HINT: heavy = HEAVY_COLS, rest = NUM_FEATURES not in HEAVY_COLS, cat = CAT_FEATURES.
    # HINT: heavy pipeline by option: "standardize" = median impute + StandardScaler;
    #       "log1p" = impute + FunctionTransformer(log1p_func, feature_names_out="one-to-one") + scaler;
    #       "clip" = impute + QuantileClipper() + scaler.
    # HINT: rest = median impute + StandardScaler. cat = most_frequent impute +
    #       OneHotEncoder(handle_unknown="ignore", sparse_output=False).
    # HINT: ColumnTransformer([("heavy",...),("num",...),("cat",...)], verbose_feature_names_out=False).
    # EXPECTED: unfitted ColumnTransformer; fit(train) then transform(val) gives dense output, plain column names.

    if num_option not in NUM_OPTIONS:
        raise ValueError(f"num_option must be one of {NUM_OPTIONS}, got {num_option!r}")
    rest = [col for col in NUM_FEATURES if col not in HEAVY_COLS]
    cat = CAT_FEATURES
    if num_option == "standardize":
        heavy_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    elif num_option == "log1p":
        heavy_pipeline = make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(log1p_func, feature_names_out="one-to-one"), StandardScaler())
    elif num_option == "clip":
        heavy_pipeline = make_pipeline(SimpleImputer(strategy="median"), QuantileClipper(), StandardScaler())
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([("heavy", heavy_pipeline, HEAVY_COLS), ("num", num, rest), ("cat", cat, CAT_FEATURES)], verbose_feature_names_out=False)


def to_frame(pre, X):
    # CONCEPT: book p.7: transformers return NumPy; wrap back with names and the original index.
    return pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out(), index=X.index)