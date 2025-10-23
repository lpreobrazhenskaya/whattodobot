from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .features import build_model_input


LABELS = ["opt", "not_opt", "opt_price", "opt_ostatki"]


@dataclass
class TrainConfig:
    text_max_features: int = 300000
    text_ngram_range: tuple = (1, 3)
    min_df: int = 3
    max_df: float = 0.999
    C: float = 2.0
    class_weight: Optional[Dict[str, float]] = None
    random_state: int = 42


class TextAndAuxVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, text_vectorizer: Optional[TfidfVectorizer] = None):
        self.text_vectorizer = text_vectorizer or TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_df=0.999
        )

    def fit(self, X: Dict[str, Any], y=None):
        self.text_vectorizer.fit(X["text"])
        return self

    def transform(self, X: Dict[str, Any]):
        X_text = self.text_vectorizer.transform(X["text"])  # sparse
        # Aux features come in as a dataframe with categorical columns
        # We'll one-hot-encode them later in the pipeline separately
        return X_text


class AuxEncoder(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.columns_: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y=None):
        self.columns_ = list(X.columns)
        self.encoder.fit(X)
        return self

    def transform(self, X: pd.DataFrame):
        return self.encoder.transform(X[self.columns_])


class OptClassifier:
    def __init__(self, cfg: Optional[TrainConfig] = None):
        self.cfg = cfg or TrainConfig()
        # Define text vectorizer with Cyrillic-friendly char n-grams
        self.text_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.cfg.text_ngram_range,
            min_df=self.cfg.min_df,
            max_df=self.cfg.max_df,
            max_features=self.cfg.text_max_features,
            lowercase=True,
        )
        self.aux_encoder = AuxEncoder()
        self.clf = LogisticRegression(
            max_iter=200,
            C=self.cfg.C,
            n_jobs=4,
            class_weight=self.cfg.class_weight,
            multi_class="auto",
            solver="saga",
            random_state=self.cfg.random_state,
        )
        self.pipeline: Optional[Pipeline] = None

    def _build_pipeline(self) -> Pipeline:
        from scipy.sparse import hstack
        from sklearn.base import TransformerMixin

        class FeatureUnion(TransformerMixin):
            def fit(self, X, y=None):
                self
                return self

            def transform(self, Xs):
                return hstack(Xs)

        pipeline = Pipeline(
            steps=[
                ("features", None),  # placeholder
            ]
        )
        self._FeatureUnion = FeatureUnion  # keep for reference
        return pipeline

    def fit(self, df: pd.DataFrame, y: List[str]):
        from scipy.sparse import hstack

        model_input = build_model_input(df)
        X_text = self.text_vectorizer.fit_transform(model_input["text"])  # csr
        X_aux = self.aux_encoder.fit_transform(model_input["aux"])  # csr
        X = hstack([X_text, X_aux])

        self.clf.fit(X, y)
        self.pipeline = Pipeline(
            steps=[
                ("text", self.text_vectorizer),
                ("aux", self.aux_encoder),
                ("clf", self.clf),
            ]
        )
        return self

    def predict(self, df: pd.DataFrame) -> List[str]:
        from scipy.sparse import hstack

        assert self.pipeline is not None, "Model is not fitted"
        model_input = build_model_input(df)
        X_text = self.text_vectorizer.transform(model_input["text"])  # csr
        X_aux = self.aux_encoder.transform(model_input["aux"])  # csr
        X = hstack([X_text, X_aux])
        return self.clf.predict(X)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        from scipy.sparse import hstack

        assert self.pipeline is not None, "Model is not fitted"
        model_input = build_model_input(df)
        X_text = self.text_vectorizer.transform(model_input["text"])  # csr
        X_aux = self.aux_encoder.transform(model_input["aux"])  # csr
        X = hstack([X_text, X_aux])
        return self.clf.predict_proba(X)

    def evaluate(self, df: pd.DataFrame, y_true: List[str]) -> Dict[str, Any]:
        y_pred = self.predict(df)
        report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        return {"report": report, "macro_f1": macro_f1}
