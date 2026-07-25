"""
ModelEvaluator Module
-----------------------
Trains candidate models and computes task-appropriate metrics, following
the multi-layered validation strategy described in the ADSLM report
(train/test split, cross-validation, standard metrics per task type).
"""

import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    silhouette_score,
)

MODEL_REGISTRY = {
    'Linear Regression': lambda: LinearRegression(),
    'Ridge Regression': lambda: Ridge(),
    'Random Forest Regressor': lambda: RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting Regressor': lambda: GradientBoostingRegressor(random_state=42),
    'Logistic Regression': lambda: LogisticRegression(max_iter=1000),
    'Support Vector Machine': lambda: SVC(),
    'Random Forest Classifier': lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting Classifier': lambda: GradientBoostingClassifier(random_state=42),
    'K-Means': lambda: KMeans(n_clusters=3, n_init=10, random_state=42),
    'DBSCAN': lambda: DBSCAN(),
    'Hierarchical Clustering': lambda: AgglomerativeClustering(n_clusters=3),
}


class ModelEvaluator:
    def __init__(self, X, y=None, task_type: str = 'regression'):
        self.X = X
        self.y = y
        self.task_type = task_type
        self.results = {}

    def evaluate_models(self, model_names: list, cv_folds: int = 5) -> dict:
        for name in model_names:
            builder = MODEL_REGISTRY.get(name)
            if builder is None:
                self.results[name] = {'error': 'model not implemented in registry'}
                continue
            try:
                if self.task_type == 'unsupervised':
                    self.results[name] = self._evaluate_clustering(builder())
                else:
                    self.results[name] = self._evaluate_supervised(builder(), cv_folds)
            except Exception as e:
                self.results[name] = {'error': str(e)}
        return self.results

    # ------------------------------------------------------------------ #
    def _evaluate_supervised(self, model, cv_folds) -> dict:
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = self._calculate_metrics(y_test, y_pred)

        # cross-validation for a more robust estimate, folds capped by sample size
        n_splits = min(cv_folds, max(2, len(self.X) // 10))
        try:
            scoring = 'r2' if self.task_type == 'regression' else 'accuracy'
            cv_scores = cross_val_score(model, self.X, self.y, cv=n_splits, scoring=scoring)
            metrics['cv_mean'] = float(cv_scores.mean())
            metrics['cv_std'] = float(cv_scores.std())
        except Exception:
            pass

        return metrics

    def _calculate_metrics(self, y_true, y_pred) -> dict:
        if self.task_type == 'regression':
            return {
                'mse': float(mean_squared_error(y_true, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
                'mae': float(mean_absolute_error(y_true, y_pred)),
                'r2': float(r2_score(y_true, y_pred)),
            }
        elif self.task_type == 'classification':
            average = 'binary' if len(set(y_true)) == 2 else 'weighted'
            return {
                'accuracy': float(accuracy_score(y_true, y_pred)),
                'precision': float(precision_score(y_true, y_pred, average=average, zero_division=0)),
                'recall': float(recall_score(y_true, y_pred, average=average, zero_division=0)),
                'f1': float(f1_score(y_true, y_pred, average=average, zero_division=0)),
            }
        return {}

    # ------------------------------------------------------------------ #
    def _evaluate_clustering(self, model) -> dict:
        labels = model.fit_predict(self.X)
        n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
        metrics = {'n_clusters_found': n_clusters_found}
        if n_clusters_found > 1:
            try:
                metrics['silhouette_score'] = float(silhouette_score(self.X, labels))
            except Exception:
                metrics['silhouette_score'] = None
        return metrics

    # ------------------------------------------------------------------ #
    def best_model(self) -> str:
        """Return the name of the top-performing model based on the
        task-appropriate primary metric."""
        primary_metric = {
            'regression': 'r2', 'classification': 'f1', 'unsupervised': 'silhouette_score'
        }.get(self.task_type)
        valid = {
            name: res for name, res in self.results.items()
            if 'error' not in res and res.get(primary_metric) is not None
        }
        if not valid:
            return None
        return max(valid, key=lambda n: valid[n][primary_metric])
