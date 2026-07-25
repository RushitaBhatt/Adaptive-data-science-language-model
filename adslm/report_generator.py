"""
ReportGenerator Module
------------------------
Synthesizes the analysis, recommendations, and evaluation results into a
human-readable PDF report with supporting visualizations.
"""

import os
import tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


class ReportGenerator:
    def __init__(self, df: pd.DataFrame, analysis_results: dict, recommendations: list,
                 evaluation_results: dict = None, output_path: str = 'adslm_report.pdf'):
        self.df = df
        self.analysis = analysis_results
        self.recommendations = recommendations
        self.evaluation_results = evaluation_results or {}
        self.output_path = output_path
        self.tmp_images = []
        self.styles = getSampleStyleSheet()
        self.styles.add(ParagraphStyle(name='SectionHeader', fontSize=15, spaceAfter=10,
                                        spaceBefore=14, textColor=colors.HexColor('#1F3864'),
                                        fontName='Helvetica-Bold'))
        self.styles.add(ParagraphStyle(name='SubHeader', fontSize=12, spaceAfter=6,
                                        spaceBefore=8, textColor=colors.HexColor('#2E5090'),
                                        fontName='Helvetica-Bold'))

    def generate(self) -> str:
        doc = SimpleDocTemplate(self.output_path, pagesize=letter,
                                 topMargin=0.6 * inch, bottomMargin=0.6 * inch)
        story = []
        story += self._title_section()
        story += self._executive_summary()
        story += self._dataset_overview()
        story += self._quality_section()
        story += self._recommendations_section()
        if self.evaluation_results:
            story += self._evaluation_section()
        story += self._charts_section()

        doc.build(story)
        self._cleanup_tmp_images()
        return self.output_path

    # ------------------------------------------------------------------ #
    def _title_section(self):
        s = self.styles
        return [
            Paragraph("Adaptive Data Science Language Model", s['Title']),
            Paragraph("Automated Dataset Analysis & Model Recommendation Report", s['Heading3']),
            Spacer(1, 20),
        ]

    def _executive_summary(self):
        s = self.styles
        target_info = self.analysis.get('target_info', {})
        problem_type = target_info.get('problem_type', 'unsupervised')
        n_rows = self.analysis.get('n_rows', 0)
        n_cols = self.analysis.get('n_cols', 0)
        top_model = self.recommendations[0]['model'] if self.recommendations else 'N/A'

        text = (f"This report analyzes a dataset with {n_rows} rows and {n_cols} features. "
                f"Based on automated characterization, the detected problem type is "
                f"<b>{problem_type.replace('_', ' ')}</b>. The top recommended model is "
                f"<b>{top_model}</b>.")
        return [
            Paragraph("Executive Summary", s['SectionHeader']),
            Paragraph(text, s['BodyText']),
            Spacer(1, 12),
        ]

    def _dataset_overview(self):
        s = self.styles
        story = [Paragraph("Dataset Overview", s['SectionHeader'])]

        feature_types = self.analysis.get('feature_types', {})
        rows = [['Feature', 'Type']]
        for col, ftype in feature_types.items():
            rows.append([col, ftype])

        table = Table(rows, colWidths=[3 * inch, 2 * inch])
        table.setStyle(self._table_style())
        story.append(table)
        story.append(Spacer(1, 12))
        return story

    def _quality_section(self):
        s = self.styles
        story = [Paragraph("Data Quality Assessment", s['SectionHeader'])]
        quality = self.analysis.get('quality', {})
        missing = self.analysis.get('missingness', {})

        rows = [['Metric', 'Value']]
        rows.append(['Duplicate Rows (%)', f"{quality.get('duplicate_pct', 0)}%"])
        rows.append(['Constant Columns', ', '.join(quality.get('constant_columns', [])) or 'None'])
        rows.append(['High-Missing Columns (>40%)', ', '.join(quality.get('high_missing_columns', [])) or 'None'])

        table = Table(rows, colWidths=[2.5 * inch, 3 * inch])
        table.setStyle(self._table_style())
        story.append(table)
        story.append(Spacer(1, 8))

        if missing:
            story.append(Paragraph("Missingness Detail", s['SubHeader']))
            m_rows = [['Column', '% Missing', 'Pattern']]
            for col, info in missing.items():
                m_rows.append([col, f"{info['pct_missing']}%", info['pattern_guess']])
            m_table = Table(m_rows, colWidths=[1.8 * inch, 1 * inch, 2.7 * inch])
            m_table.setStyle(self._table_style())
            story.append(m_table)

        story.append(Spacer(1, 12))
        return story

    def _recommendations_section(self):
        s = self.styles
        story = [Paragraph("Model Recommendations", s['SectionHeader'])]

        for i, rec in enumerate(self.recommendations, 1):
            story.append(Paragraph(f"{i}. {rec['model']} — Score: {rec['score']}/100 "
                                    f"(Confidence: {rec['confidence']})", s['SubHeader']))
            reasoning_text = "; ".join(rec['reasoning'])
            story.append(Paragraph(reasoning_text, s['BodyText']))
            story.append(Spacer(1, 6))

        story.append(Spacer(1, 12))
        return story

    def _evaluation_section(self):
        s = self.styles
        story = [Paragraph("Model Evaluation Results", s['SectionHeader'])]

        all_metric_keys = set()
        for res in self.evaluation_results.values():
            all_metric_keys.update(res.keys())
        all_metric_keys.discard('error')
        metric_cols = sorted(all_metric_keys)

        rows = [['Model'] + metric_cols]
        for name, res in self.evaluation_results.items():
            if 'error' in res:
                rows.append([name, f"Error: {res['error']}"] + [''] * (len(metric_cols) - 1))
                continue
            row = [name]
            for m in metric_cols:
                val = res.get(m)
                row.append(f"{val:.4f}" if isinstance(val, float) else str(val))
            rows.append(row)

        table = Table(rows, colWidths=[1.6 * inch] + [0.85 * inch] * len(metric_cols))
        table.setStyle(self._table_style())
        story.append(table)
        story.append(Spacer(1, 12))
        return story

    def _charts_section(self):
        s = self.styles
        story = [PageBreak(), Paragraph("Visualizations", s['SectionHeader'])]

        # Recommendation score bar chart
        if self.recommendations:
            path = self._chart_recommendation_scores()
            if path:
                story.append(Image(path, width=5.5 * inch, height=3 * inch))
                story.append(Spacer(1, 12))

        # Correlation heatmap
        corr_matrix = self.analysis.get('correlations', {}).get('matrix', {})
        if corr_matrix:
            path = self._chart_correlation_heatmap(corr_matrix)
            if path:
                story.append(Image(path, width=5.5 * inch, height=4.5 * inch))

        return story

    # ------------------------------------------------------------------ #
    def _chart_recommendation_scores(self):
        try:
            names = [r['model'] for r in self.recommendations]
            scores = [r['score'] for r in self.recommendations]
            fig, ax = plt.subplots(figsize=(7, 3.5))
            bars = ax.barh(names, scores, color='#2E5090')
            ax.set_xlabel('Score (0-100)')
            ax.set_title('Model Recommendation Scores')
            ax.set_xlim(0, 100)
            for bar, score in zip(bars, scores):
                ax.text(score + 1, bar.get_y() + bar.get_height() / 2, str(score), va='center')
            plt.tight_layout()
            path = self._save_tmp_fig(fig)
            return path
        except Exception:
            return None

    def _chart_correlation_heatmap(self, corr_matrix: dict):
        try:
            corr_df = pd.DataFrame(corr_matrix)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(corr_df, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax,
                        cbar_kws={'shrink': 0.8})
            ax.set_title('Feature Correlation Matrix')
            plt.tight_layout()
            path = self._save_tmp_fig(fig)
            return path
        except Exception:
            return None

    def _save_tmp_fig(self, fig):
        fd, path = tempfile.mkstemp(suffix='.png')
        os.close(fd)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        self.tmp_images.append(path)
        return path

    def _cleanup_tmp_images(self):
        for path in self.tmp_images:
            try:
                os.remove(path)
            except OSError:
                pass

    @staticmethod
    def _table_style():
        return TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1F3864')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8.5),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F2F5FA')]),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ])
