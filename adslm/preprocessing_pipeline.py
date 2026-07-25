"""
PreprocessingPipeline Module
------------------------------
Adapts preprocessing to the feature types and target model family:
missing-value handling, categorical encoding, scaling, and simple
feature interactions — as described in the ADSLM report section 4.3.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder


DISTANCE_BASED_MODELS = {'K-Means', 'DBSCAN', 'Hierarchical Clustering',
                          'Support Vector Machine', 'Logistic Regression'}


class PreprocessingPipeline:
    def __init__(self, df: pd.DataFrame, feature_types: dict, target_column: str = None,
                 target_model_family: str = 'tree_based'):
        """
        target_model_family: 'distance_based' -> MinMaxScaler
                              'gradient_based' -> StandardScaler
                              'tree_based'     -> no scaling required
        """
        self.df = df.copy()
        self.feature_types = feature_types
        self.target_column = target_column
        self.target_model_family = target_model_family
        self.encoders = {}
        self.scaler = None
        self.dropped_columns = []

    def execute(self) -> pd.DataFrame:
        self._handle_missing_values()
        before = len(self.df)
        self.df.drop_duplicates(inplace=True)
        self.dedup_removed = before - len(self.df)
        self._encode_categorical_features()
        self._scale_numerical_features()
        self._create_feature_interactions()
        return self.df

    # ------------------------------------------------------------------ #
    def _handle_missing_values(self):
        for col in list(self.df.columns):
            if col == self.target_column:
                # never impute the target — drop rows missing it instead
                self.df.dropna(subset=[col], inplace=True)
                continue

            missing_pct = self.df[col].isnull().mean()
            if missing_pct == 0:
                continue

            if missing_pct > 0.4:
                self.df.drop(columns=[col], inplace=True)
                self.dropped_columns.append(col)
                continue

            ftype = self.feature_types.get(col, 'numerical')
            if ftype in ('numerical', 'ordinal'):
                self.df[col] = self.df[col].fillna(self.df[col].median())
            elif ftype == 'temporal':
                self.df[col] = self.df[col].ffill()
            else:  # categorical / text
                mode = self.df[col].mode()
                fill_val = mode[0] if len(mode) else 'missing'
                self.df[col] = self.df[col].fillna(fill_val)

    # ------------------------------------------------------------------ #
    def _encode_categorical_features(self):
        for col, ftype in self.feature_types.items():
            if col not in self.df.columns or col == self.target_column:
                continue
            if ftype != 'categorical':
                continue

            n_unique = self.df[col].nunique()
            if n_unique <= 10:
                dummies = pd.get_dummies(self.df[col], prefix=col, drop_first=True)
                self.df = pd.concat([self.df.drop(columns=[col]), dummies], axis=1)
            else:
                # high-cardinality -> label encode as a compact stand-in for target encoding
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col].astype(str))
                self.encoders[col] = le

        # encode target if it's categorical (for classification)
        if self.target_column and self.target_column in self.df.columns:
            if self.feature_types.get(self.target_column) == 'categorical':
                le = LabelEncoder()
                self.df[self.target_column] = le.fit_transform(self.df[self.target_column].astype(str))
                self.encoders[self.target_column] = le

    # ------------------------------------------------------------------ #
    def _scale_numerical_features(self):
        numeric_cols = [
            c for c, t in self.feature_types.items()
            if t in ('numerical', 'ordinal') and c in self.df.columns and c != self.target_column
        ]
        if not numeric_cols:
            return

        if self.target_model_family == 'distance_based':
            self.scaler = MinMaxScaler()
        elif self.target_model_family == 'gradient_based':
            self.scaler = StandardScaler()
        else:
            return  # tree-based models don't require scaling

        self.df[numeric_cols] = self.scaler.fit_transform(self.df[numeric_cols])

    # ------------------------------------------------------------------ #
    def _create_feature_interactions(self, max_pairs: int = 3, corr_threshold: float = 0.5):
        numeric_cols = [
            c for c, t in self.feature_types.items()
            if t in ('numerical', 'ordinal') and c in self.df.columns and c != self.target_column
        ]
        if len(numeric_cols) < 2:
            return

        corr = self.df[numeric_cols].corr().abs()
        pairs_added = 0
        seen = set()
        for c1 in numeric_cols:
            for c2 in numeric_cols:
                if c1 >= c2 or (c1, c2) in seen:
                    continue
                seen.add((c1, c2))
                if corr.loc[c1, c2] >= corr_threshold and pairs_added < max_pairs:
                    new_col = f'{c1}_x_{c2}'
                    self.df[new_col] = self.df[c1] * self.df[c2]
                    pairs_added += 1
