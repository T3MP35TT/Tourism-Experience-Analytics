"""One-candidate isolated worker for the broad model tournament."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
from src.model_tournament import _run_cv_candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", choices=["regression", "classification"], required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overrides", default="{}")
    args = parser.parse_args()
    payload = joblib.load(args.payload)
    folds, fit_time = _run_cv_candidate(
        args.model, args.task, payload["X"], payload["y"], payload["groups"],
        payload["folds"], args.random_state, json.loads(args.overrides),
    )
    Path(args.output).write_text(json.dumps({
        "fold_metrics": folds,
        "fit_time_seconds": fit_time,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
