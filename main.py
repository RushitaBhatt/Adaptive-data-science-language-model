"""
ADSLM CLI Entry Point
-----------------------
Usage:
    python main.py --input data.csv --target price --output report.pdf
    python main.py --input data.csv --output report.pdf          # unsupervised (no target)
"""

import argparse
import sys
import pandas as pd

from adslm import PipelineOrchestrator


def parse_args():
    parser = argparse.ArgumentParser(description="Adaptive Data Science Language Model (ADSLM)")
    parser.add_argument('--input', required=True, help='Path to input CSV file')
    parser.add_argument('--target', default=None, help='Name of target column (omit for unsupervised)')
    parser.add_argument('--output', default='adslm_report.pdf', help='Path to output PDF report')
    parser.add_argument('--no-eval', action='store_true', help='Skip model training/evaluation step')
    parser.add_argument('--processed-csv', default=None,
                         help='Optional: path to save the preprocessed dataset as CSV')
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        print(f"Error reading input file: {e}", file=sys.stderr)
        sys.exit(1)

    if args.target and args.target not in df.columns:
        print(f"Error: target column '{args.target}' not found in dataset columns: "
              f"{list(df.columns)}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Running ADSLM pipeline...")

    orchestrator = PipelineOrchestrator(
        df, target_column=args.target,
        output_report_path=args.output,
        run_evaluation=not args.no_eval,
    )
    results = orchestrator.run()

    print("\n=== Detected Problem Type & Top Recommendations ===")
    for i, rec in enumerate(results['recommendations'], 1):
        print(f"{i}. {rec['model']}  |  Score: {rec['score']}/100  |  Confidence: {rec['confidence']}")
        for reason in rec['reasoning']:
            print(f"     - {reason}")

    if results['evaluation_results']:
        print("\n=== Evaluation Results ===")
        for name, metrics in results['evaluation_results'].items():
            print(f"{name}: {metrics}")

    if args.processed_csv:
        results['processed_df'].to_csv(args.processed_csv, index=False)
        print(f"\nPreprocessed dataset saved to: {args.processed_csv}")

    print(f"\nReport generated: {results['report_path']}")


if __name__ == '__main__':
    main()
