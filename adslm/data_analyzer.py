"""
DataAnalyzer Module
--------------------
Characterizes dataset properties: feature types, statistics, missingness,
correlations, and overall data quality. This is the foundation the
ModelRecommender and PreprocessingPipeline both build on.
"""

import numpy as np
import pandas as pd


class DataAnalyzer:
    def __init__(self, df: pd.DataFrame, target_column: str = None):
        self.df = df.copy()
        self.target_column = target_column
        self.features = {}
        self.analysis_results = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def analyze(self) -> dict:
        self.features = self._detect_feature_types()
        self.analysis_results['n_rows'] = len(self.df)
        self.analysis_results['n_cols'] = len(self.df.columns)
        self.analysis_results['feature_types'] = self.features
        self.analysis_results['stats'] = self._get_statistics()
        self.analysis_results['missingness'] = self._assess_missingness()
        self.analysis_results['quality'] = self._assess_quality()
        self.analysis_results['correlations'] = self._compute_correlations()
        self.analysis_results['target_info'] = self._analyze_target()
        self.analysis_results['temporal_index'] = self._detect_temporal_index()
        return self.analysis_results

    # ------------------------------------------------------------------ #
    # Feature type detection
    # ------------------------------------------------------------------ #
    def _detect_feature_types(self) -> dict:
        features = {}
        for col in self.df.columns:
            series = self.df[col]
            if pd.api.types.is_datetime64_any_dtype(series):
                features[col] = 'temporal'
            elif pd.api.types.is_numeric_dtype(series):
                unique_vals = series.nunique(dropna=True)
                # Small integer cardinality often signals a categorical/ordinal code
                if pd.api.types.is_integer_dtype(series) and unique_vals <= max(10, int(0.02 * len(series))):
                    features[col] = 'ordinal'
                else:
                    features[col] = 'numerical'
            else:
                # try datetime parse (only if values look date-like, to avoid false positives)
                sample = series.dropna().iloc[:20]
                looks_date_like = sample.astype(str).str.match(
                    r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}'
                ).all() if len(sample) else False
                if looks_date_like:
                    try:
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            pd.to_datetime(sample, errors='raise')
                        features[col] = 'temporal'
                        continue
                    except Exception:
                        pass
                unique_ratio = series.nunique(dropna=True) / max(len(series), 1)
                features[col] = 'categorical' if unique_ratio < 0.5 else 'text'
        return features

    # ------------------------------------------------------------------ #
    # Statistics
    # ------------------------------------------------------------------ #
    def _get_statistics(self) -> dict:
        stats = {}
        for col, ftype in self.features.items():
            if ftype in ('numerical', 'ordinal'):
                s = self.df[col].dropna()
                if len(s) == 0:
                    continue
                stats[col] = {
                    'mean': float(s.mean()),
                    'median': float(s.median()),
                    'std': float(s.std()) if len(s) > 1 else 0.0,
                    'min': float(s.min()),
                    'max': float(s.max()),
                    'skewness': float(s.skew()) if len(s) > 2 else 0.0,
                    'kurtosis': float(s.kurt()) if len(s) > 3 else 0.0,
                    'outlier_pct': self._outlier_pct(s),
                }
            elif ftype in ('categorical', 'text'):
                vc = self.df[col].value_counts(dropna=True)
                stats[col] = {
                    'n_unique': int(self.df[col].nunique(dropna=True)),
                    'top_value': str(vc.index[0]) if len(vc) else None,
                    'top_freq': int(vc.iloc[0]) if len(vc) else 0,
                }
        return stats

    @staticmethod
    def _outlier_pct(s: pd.Series) -> float:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            return 0.0
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = ((s < lower) | (s > upper)).sum()
        return float(outliers / len(s) * 100)

    # ------------------------------------------------------------------ #
    # Missingness
    # ------------------------------------------------------------------ #
    def _assess_missingness(self) -> dict:
        missing = {}
        for col in self.df.columns:
            pct = float(self.df[col].isnull().mean() * 100)
            if pct > 0:
                missing[col] = {
                    'pct_missing': round(pct, 2),
                    'pattern_guess': self._guess_missing_pattern(col),
                }
        return missing

    def _guess_missing_pattern(self, col: str) -> str:
        """Very lightweight heuristic: correlate missingness indicator with
        other numeric columns to distinguish MCAR vs MAR. Not a substitute
        for Little's MCAR test, but gives a directional signal."""
        indicator = self.df[col].isnull().astype(int)
        if indicator.sum() == 0 or indicator.sum() == len(indicator):
            return 'MCAR (no variation to test)'
        numeric_cols = [c for c, t in self.features.items()
                        if t == 'numerical' and c != col]
        max_corr = 0.0
        for other in numeric_cols:
            try:
                corr = abs(indicator.corr(self.df[other].fillna(self.df[other].median())))
                if not np.isnan(corr):
                    max_corr = max(max_corr, corr)
            except Exception:
                continue
        if max_corr > 0.3:
            return 'MAR (likely — correlates with other features)'
        return 'MCAR (likely — no strong correlation found)'

    # ------------------------------------------------------------------ #
    # Data quality
    # ------------------------------------------------------------------ #
    def _assess_quality(self) -> dict:
        n = len(self.df)
        duplicate_pct = float(self.df.duplicated().mean() * 100) if n else 0.0
        constant_cols = [c for c in self.df.columns if self.df[c].nunique(dropna=True) <= 1]
        high_missing_cols = [c for c, info in self._assess_missingness().items()
                              if info['pct_missing'] > 40]
        return {
            'duplicate_pct': round(duplicate_pct, 2),
            'constant_columns': constant_cols,
            'high_missing_columns': high_missing_cols,
            'n_rows': n,
            'n_features': len(self.df.columns),
        }

    # ------------------------------------------------------------------ #
    # Correlations
    # ------------------------------------------------------------------ #
    def _compute_correlations(self) -> dict:
        numeric_cols = [c for c, t in self.features.items() if t in ('numerical', 'ordinal')]
        if len(numeric_cols) < 2:
            return {'matrix': {}, 'multicollinear_pairs': [], 'target_correlations': {}}

        corr_matrix = self.df[numeric_cols].corr()
        multicollinear_pairs = []
        for i, c1 in enumerate(numeric_cols):
            for c2 in numeric_cols[i + 1:]:
                val = corr_matrix.loc[c1, c2]
                if pd.notnull(val) and abs(val) > 0.85:
                    multicollinear_pairs.append((c1, c2, round(float(val), 3)))

        target_corrs = {}
        if self.target_column and self.target_column in numeric_cols:
            target_corrs = {
                c: round(float(corr_matrix.loc[c, self.target_column]), 3)
                for c in numeric_cols if c != self.target_column
            }

        return {
            'matrix': corr_matrix.round(3).to_dict(),
            'multicollinear_pairs': multicollinear_pairs,
            'target_correlations': target_corrs,
        }

    # ------------------------------------------------------------------ #
    # Target analysis (drives problem-type detection)
    # ------------------------------------------------------------------ #
    def _analyze_target(self) -> dict:
        if not self.target_column or self.target_column not in self.df.columns:
            return {'has_target': False, 'problem_type': 'unsupervised'}

        target = self.df[self.target_column].dropna()
        ftype = self.features.get(self.target_column)

        if ftype == 'temporal':
            problem_type = 'time_series'
        elif ftype in ('categorical', 'ordinal') or (
            ftype == 'numerical' and target.nunique() <= max(20, int(0.05 * len(target)))
        ):
            problem_type = 'classification'
        else:
            problem_type = 'regression'

        return {
            'has_target': True,
            'problem_type': problem_type,
            'n_classes': int(target.nunique()) if problem_type == 'classification' else None,
            'class_balance': target.value_counts(normalize=True).round(3).to_dict()
            if problem_type == 'classification' else None,
        }

    def _detect_temporal_index(self) -> bool:
        if pd.api.types.is_datetime64_any_dtype(self.df.index):
            return True
        return any(t == 'temporal' for t in self.features.values())
