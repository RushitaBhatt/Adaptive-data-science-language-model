"""
PipelineOrchestrator Module
-----------------------------
Wires together DataAnalyzer -> ModelRecommender -> PreprocessingPipeline
-> ModelEvaluator -> ReportGenerator into the single automated workflow
described in the ADSLM report (section 3, "Pipeline Orchestrator").
"""

import pandas as pd

from .data_analyzer import DataAnalyzer
from .model_recommender import ModelRecommender
from .preprocessing_pipeline import PreprocessingPipeline
from .model_evaluator import ModelEvaluator
from .report_generator import ReportGenerator


MODEL_FAMILY_MAP = {
    'Linear Regression': 'gradient_based', 'Ridge Regression': 'gradient_based',
    'Logistic Regression': 'gradient_based', 'Support Vector Machine': 'distance_based',
    'K-Means': 'distance_based', 'DBSCAN': 'distance_based', 'Hierarchical Clustering': 'distance_based',
    'Random Forest Regressor': 'tree_based', 'Random Forest Classifier': 'tree_based',
    'Gradient Boosting Regressor': 'tree_based', 'Gradient Boosting Classifier': 'tree_based',
}


class PipelineOrchestrator:
    def __init__(self, df: pd.DataFrame, target_column: str = None,
                 output_report_path: str = 'adslm_report.pdf', run_evaluation: bool = True):
        self.df = df
        self.target_column = target_column
        self.output_report_path = output_report_path
        self.run_evaluation = run_evaluation

        self.analysis_results = None
        self.recommendations = None
        self.processed_df = None
        self.evaluation_results = None

    def run(self) -> dict:
        # 1. Analyze
        analyzer = DataAnalyzer(self.df, target_column=self.target_column)
        self.analysis_results = analyzer.analyze()

        # 2. Recommend
        recommender = ModelRecommender(self.analysis_results)
        self.recommendations = recommender.recommend_models(top_n=3)
        problem_type = recommender.problem_type

        # 3. Preprocess (using the top recommendation's model family to decide scaling)
        top_model_family = MODEL_FAMILY_MAP.get(
            self.recommendations[0]['model'] if self.recommendations else '', 'tree_based'
        )
        preprocessor = PreprocessingPipeline(
            self.df, analyzer.features, target_column=self.target_column,
            target_model_family=top_model_family
        )
        self.processed_df = preprocessor.execute()

        # 4. Evaluate (optional — requires a usable target/features)
        if self.run_evaluation:
            self.evaluation_results = self._evaluate(problem_type)

        # 5. Report
        report_gen = ReportGenerator(
            self.df, self.analysis_results, self.recommendations,
            evaluation_results=self.evaluation_results, output_path=self.output_report_path
        )
        report_path = report_gen.generate()

        return {
            'analysis_results': self.analysis_results,
            'recommendations': self.recommendations,
            'processed_df': self.processed_df,
            'evaluation_results': self.evaluation_results,
            'report_path': report_path,
        }

    def _evaluate(self, problem_type: str):
        if problem_type == 'unsupervised':
            numeric_cols = [c for c, t in self.analysis_results['feature_types'].items()
                             if t in ('numerical', 'ordinal') and c in self.processed_df.columns]
            if not numeric_cols:
                return None
            X = self.processed_df[numeric_cols].dropna()
            evaluator = ModelEvaluator(X, task_type='unsupervised')
        else:
            if self.target_column not in self.processed_df.columns:
                return None
            y = self.processed_df[self.target_column]
            X = self.processed_df.drop(columns=[self.target_column])
            X = X.select_dtypes(include=['number', 'bool'])
            valid_idx = y.notna() & X.notna().all(axis=1)
            X, y = X[valid_idx], y[valid_idx]
            if len(X) < 10:
                return None
            evaluator = ModelEvaluator(X, y, task_type=problem_type)

        model_names = [r['model'] for r in self.recommendations]
        return evaluator.evaluate_models(model_names)
