# Contributing to ADSLM

Thanks for your interest in improving ADSLM! Bug reports, ideas and pull requests are all welcome.

## Getting set up

```bash
python -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
python main.py --input sample_data/iris.csv --target target --output report.pdf
streamlit run app.py             # optional web interface
```

## Running the checks

```bash
python -m pytest -q
```

The suite has unit tests for each pipeline stage plus end-to-end and command-line tests on the files in `sample_data/`. Please add a test for any new behavior or bug fix.

## Making a change

1. Fork the repository and create a branch from `main` (for example `fix/short-description`).
2. Keep each pull request focused on one change.
3. Run the checks above and make sure they pass.
4. Open a pull request and fill in the template. Explain *what* changed and *why*.

## Reporting bugs and requesting features

Use the issue templates. For bugs, include the steps to reproduce, what you expected and what actually happened.

## Code of conduct

Be respectful and constructive. Everyone is here to learn.
