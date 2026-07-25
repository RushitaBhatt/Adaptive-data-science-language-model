"""
ModelRecommender Module
------------------------
Given the DataAnalyzer's output, produces a ranked list of candidate ML
models with scores (0-100), confidence levels, and human-readable
justifications — matching the decision logic in the ADSLM report.
"""

CANDIDATE_MODELS = {
    'regression': [
        {'name': 'Linear Regression', 'handles_categorical': False, 'sensitive_to_outliers': True,
         'min_rows': 20, 'good_for_nonlinear': False},
        {'name': 'Ridge Regression', 'handles_categorical': False, 'sensitive_to_outliers': True,
         'min_rows': 20, 'good_for_nonlinear': False},
        {'name': 'Random Forest Regressor', 'handles_categorical': True, 'sensitive_to_outliers': False,
         'min_rows': 50, 'good_for_nonlinear': True},
        {'name': 'Gradient Boosting Regressor', 'handles_categorical': True, 'sensitive_to_outliers': False,
         'min_rows': 50, 'good_for_nonlinear': True},
    ],
    'classification': [
        {'name': 'Logistic Regression', 'handles_categorical': False, 'sensitive_to_outliers': True,
         'min_rows': 20, 'good_for_nonlinear': False},
        {'name': 'Support Vector Machine', 'handles_categorical': False, 'sensitive_to_outliers': True,
         'min_rows': 20, 'good_for_nonlinear': True},
        {'name': 'Random Forest Classifier', 'handles_categorical': True, 'sensitive_to_outliers': False,
         'min_rows': 50, 'good_for_nonlinear': True},
        {'name': 'Gradient Boosting Classifier', 'handles_categorical': True, 'sensitive_to_outliers': False,
         'min_rows': 50, 'good_for_nonlinear': True},
    ],
    'unsupervised': [
        {'name': 'K-Means', 'handles_categorical': False, 'sensitive_to_outliers': True,
         'min_rows': 10, 'good_for_nonlinear': False},
        {'name': 'DBSCAN', 'handles_categorical': False, 'sensitive_to_outliers': False,
         'min_rows': 10, 'good_for_nonlinear': True},
        {'name': 'Hierarchical Clustering', 'handles_categorical': False, 'sensitive_to_outliers': True,
         'min_rows': 10, 'good_for_nonlinear': True},
    ],
    'time_series': [
        {'name': 'ARIMA', 'handles_categorical': False, 'sensitive_to_outliers': True,
         'min_rows': 30, 'good_for_nonlinear': False},
        {'name': 'Prophet', 'handles_categorical': False, 'sensitive_to_outliers': False,
         'min_rows': 30, 'good_for_nonlinear': True},
        {'name': 'LSTM', 'handles_categorical': False, 'sensitive_to_outliers': False,
         'min_rows': 200, 'good_for_nonlinear': True},
    ],
}


class ModelRecommender:
    def __init__(self, analysis_results: dict):
        self.analysis = analysis_results
        self.problem_type = self._determine_problem_type()
        self.recommendations = []

    # ------------------------------------------------------------------ #
    def _determine_problem_type(self) -> str:
        target_info = self.analysis.get('target_info', {})
        if not target_info.get('has_target', False):
            return 'unsupervised'
        return target_info.get('problem_type', 'unsupervised')

    def recommend_models(self, top_n: int = 3) -> list:
        candidates = CANDIDATE_MODELS.get(self.problem_type, [])
        n_rows = self.analysis.get('n_rows', 0)
        feature_types = self.analysis.get('feature_types', {})
        n_categorical = sum(1 for t in feature_types.values() if t == 'categorical')
        n_numerical = sum(1 for t in feature_types.values() if t in ('numerical', 'ordinal'))
        has_outliers = any(
            s.get('outlier_pct', 0) > 5
            for s in self.analysis.get('stats', {}).values()
            if isinstance(s, dict) and 'outlier_pct' in s
        )
        has_nonlinear_signal = self._has_nonlinear_signal()

        scored = []
        for model in candidates:
            score, reasons = self._score_model(
                model, n_rows, n_categorical, n_numerical, has_outliers, has_nonlinear_signal
            )
            scored.append({
                'model': model['name'],
                'score': score,
                'confidence': self._confidence_label(score),
                'reasoning': reasons,
            })

        scored.sort(key=lambda x: x['score'], reverse=True)
        self.recommendations = scored[:top_n]
        return self.recommendations

    # ------------------------------------------------------------------ #
    def _has_nonlinear_signal(self) -> bool:
        stats = self.analysis.get('stats', {})
        for s in stats.values():
            if isinstance(s, dict) and abs(s.get('skewness', 0)) > 1.0:
                return True
        return False

    def _score_model(self, model, n_rows, n_categorical, n_numerical, has_outliers, has_nonlinear):
        score = 50
        reasons = []

        # Row-count suitability
        if n_rows >= model['min_rows']:
            bump = 10
            score += bump
            reasons.append(f"dataset size ({n_rows} rows) meets the model's minimum requirement")
        else:
            score -= 15
            reasons.append(f"dataset is smaller ({n_rows} rows) than typically recommended for this model")

        # Categorical feature handling
        if n_categorical > 0:
            if model['handles_categorical']:
                score += 10
                reasons.append(f"handles the {n_categorical} categorical feature(s) natively")
            else:
                score -= 10
                reasons.append(f"requires encoding for the {n_categorical} categorical feature(s) present")

        # Outlier sensitivity
        if has_outliers:
            if model['sensitive_to_outliers']:
                score -= 10
                reasons.append("dataset contains outliers, which this model is sensitive to")
            else:
                score += 10
                reasons.append("robust to the outliers detected in the dataset")

        # Non-linearity
        if has_nonlinear:
            if model['good_for_nonlinear']:
                score += 10
                reasons.append("well-suited to the non-linear relationships detected (high feature skew)")
            else:
                score -= 5
                reasons.append("may underperform given non-linear relationships detected in the data")

        # Feature count compatibility
        if n_numerical > 20 and model['good_for_nonlinear']:
            score += 5
            reasons.append(f"scales well with the {n_numerical} numerical features present")

        score = max(0, min(100, score))
        return score, reasons

    @staticmethod
    def _confidence_label(score: int) -> str:
        if score >= 80:
            return 'High'
        elif score >= 60:
            return 'Medium'
        return 'Low — manual validation recommended'
