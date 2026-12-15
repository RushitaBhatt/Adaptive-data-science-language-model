# 🧠 ADSLM — Adaptive Data Science Language Model

[![CI](https://github.com/RushitaBhatt/Adaptive-data-science-language-model/actions/workflows/ci.yml/badge.svg)](https://github.com/RushitaBhatt/Adaptive-data-science-language-model/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ADSLM (Adaptive Data Science Language Model) is an automated data science pipeline designed to simplify dataset analysis, preprocessing, machine learning model recommendation, model evaluation, and report generation.

It helps users understand their datasets and identify suitable machine learning approaches without manually performing every step of the data science workflow.

## ✨ Features

- **Dataset Characterization:** Identifies numerical, categorical, ordinal and temporal features.
- **Data Quality Analysis:** Examines missing values, statistical properties, correlations and data quality issues.
- **Problem Type Detection:** Identifies regression, classification, clustering and time-series tasks.
- **Model Recommendation:** Ranks suitable machine learning models and provides explanations for recommendations.
- **Automated Preprocessing:** Handles missing values, categorical encoding and numerical scaling.
- **Model Evaluation:** Evaluates recommended models using task-appropriate performance metrics.
- **PDF Report Generation:** Generates reports containing analysis results, recommendations and evaluation summaries.
- **Streamlit Interface:** Provides a browser-based interface for uploading datasets and running the pipeline.

## 🛠️ Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Web Interface:** Streamlit
- **Reports:** PDF generation

Refer to `requirements.txt` for the exact package dependencies.

## ⚙️ Getting Started

### Prerequisites

- Python 3.9 or a compatible version for the installed dependencies
- pip
- A CSV dataset

### 1. Clone the repository

```bash
git clone https://github.com/RushitaBhatt/Adaptive-data-science-language-model.git
```

### 2. Navigate into the project

```bash
cd Adaptive-data-science-language-model
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Run the pipeline for classification or regression

Provide the dataset and target column:

```bash
python main.py --input your_data.csv --target your_target_column --output report.pdf
```

### Run the pipeline for clustering

For datasets without a target column:

```bash
python main.py --input your_data.csv --output report.pdf
```

### Additional options

Skip model training and evaluation:

```bash
python main.py --input your_data.csv --no-eval
```

Save the processed dataset:

```bash
python main.py --input your_data.csv --target target --processed-csv processed.csv
```

## 🌐 Streamlit Web Interface

ADSLM also provides a Streamlit interface for users who prefer a graphical workflow.

Run:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

Upload a CSV dataset, select the target column when applicable, and run the analysis.

## 📊 Evaluation Metrics

Depending on the detected problem type, the pipeline uses metrics such as:

| Problem Type | Evaluation Metrics |
|---|---|
| Regression | R², RMSE |
| Classification | Accuracy, F1-score |
| Clustering | Silhouette Score |

## 📂 Project Structure

```text
Adaptive-data-science-language-model/
│
├── adslm/
│   ├── __init__.py
│   ├── data_analyzer.py
│   ├── model_recommender.py
│   ├── preprocessing_pipeline.py
│   ├── model_evaluator.py
│   ├── report_generator.py
│   └── pipeline_orchestrator.py
│
├── sample_data/
├── sample_reports/
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## ⚠️ Current Limitations

- Time-series problem detection is available, but dedicated model training for this task is not fully implemented.
- Missingness pattern classification uses a lightweight heuristic rather than formal statistical tests.
- Very large datasets may require additional memory optimization.
- Model recommendations should be treated as guidance, not a guarantee of the best possible model.

## 🔮 Future Improvements

- Add dedicated time-series forecasting models.
- Improve preprocessing strategies for complex datasets.
- Introduce support for larger datasets.
- Add more evaluation metrics and model comparison visualizations.
- Improve interactive report exploration.

## 🧪 Running Tests

The suite covers each pipeline stage, an end-to-end run on the sample datasets, and the command-line interface:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## 🤝 Contributing

Contributions, bug reports and feature suggestions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and guidelines.

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Submit a pull request.


## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

**Developed by [Rushita Bhatt](https://github.com/RushitaBhatt)**
