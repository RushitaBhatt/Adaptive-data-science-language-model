# ADSLM — Adaptive Data Science Language Model

A working implementation of the system described in the ADSLM engineering report:
automatic dataset characterization, model recommendation, adaptive preprocessing,
model evaluation, and PDF report generation — end to end, from one command.

## Install

```bash
pip install -r requirements.txt
```

## Run

**Classification / Regression (with a target column):**
```bash
python main.py --input your_data.csv --target your_target_column --output report.pdf
```

**Unsupervised / Clustering (no target column):**
```bash
python main.py --input your_data.csv --output report.pdf
```

**Options:**
- `--no-eval` — skip model training/evaluation (analysis + recommendations only, faster)
- `--processed-csv out.csv` — also save the cleaned/preprocessed dataset

## What it does

1. **DataAnalyzer** — detects feature types (numerical/categorical/ordinal/temporal),
   computes statistics, missingness patterns, correlations, and data quality flags.
2. **ModelRecommender** — detects the problem type (regression / classification /
   clustering / time-series) and scores candidate models (0–100) with plain-English
   justifications and a confidence label.
3. **PreprocessingPipeline** — imputes missing values, drops high-missingness columns,
   encodes categoricals, scales numerics (chosen based on the top-recommended model's
   family), and adds a few correlated feature interactions.
4. **ModelEvaluator** — trains the top-3 recommended models on an 80/20 split plus
   cross-validation, reporting task-appropriate metrics (R²/RMSE for regression,
   accuracy/F1 for classification, silhouette score for clustering).
5. **ReportGenerator** — assembles everything into a PDF with summary tables, a
   recommendation score chart, and a correlation heatmap.

## Project layout

```
adslm_project/
├── adslm/
│   ├── __init__.py
│   ├── data_analyzer.py
│   ├── model_recommender.py
│   ├── preprocessing_pipeline.py
│   ├── model_evaluator.py
│   ├── report_generator.py
│   └── pipeline_orchestrator.py
├── main.py                # CLI entry point
├── requirements.txt
└── README.md
```

## Using it as a library

```python
import pandas as pd
from adslm import PipelineOrchestrator

df = pd.read_csv("data.csv")
orchestrator = PipelineOrchestrator(df, target_column="price", output_report_path="report.pdf")
results = orchestrator.run()

print(results["recommendations"])       # ranked model list with scores/reasoning
print(results["evaluation_results"])    # trained-model metrics
processed_df = results["processed_df"]  # cleaned/encoded/scaled dataframe
```

## Web App

A Streamlit web interface (`app.py`) is included — upload a CSV, pick a target column,
click "Run," and download the PDF report and cleaned CSV from the browser.

**Run it locally first:**
```bash
streamlit run app.py
```
This opens at `http://localhost:8501`.

## Deploying online (free, ~5 minutes) — Streamlit Community Cloud

1. **Push this project to a GitHub repo** (public or private).
   ```bash
   cd adslm_project
   git init
   git add .
   git commit -m "ADSLM project"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Go to **https://share.streamlit.io** and sign in with GitHub.
3. Click **"New app"**, select your repo/branch, and set the main file path to `app.py`.
4. Click **Deploy**. Streamlit installs `requirements.txt` automatically and gives you a
   public URL like `https://your-app-name.streamlit.app` within a couple of minutes.
5. Share that link — anyone can upload their own CSV and use the tool without installing anything.

**Alternative free/low-cost hosts** if you want something other than Streamlit Community Cloud:
- **Render** (render.com) — connect your GitHub repo, set the start command to
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`, choose the free web
  service tier.
- **Hugging Face Spaces** (huggingface.co/spaces) — create a new Space, choose the
  "Streamlit" SDK, and push this code to the Space's git repo.
- **Railway** (railway.app) — connect the repo, it auto-detects `requirements.txt`; set
  the same start command as Render.

All three are free-tier friendly and require no server management — you just push code
and get a link back.

## Notes / limitations

- Time-series problem type is detected (temporal index/column), but ARIMA/Prophet/LSTM
  training isn't wired into `ModelEvaluator` yet — recommendations still work, evaluation
  for this path is a good next extension (matches the report's "Future Enhancements").
- Missingness pattern classification (MCAR/MAR) is a lightweight correlation heuristic,
  not a formal statistical test (e.g. Little's MCAR test) — good enough for guidance,
  not for a rigorous missing-data analysis.
- For very large datasets (>500K rows), consider adding the sampling/Dask hooks described
  in the report's Scalability section — the current pipeline runs fully in-memory.
