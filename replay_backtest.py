"""Recompute the public walk-forward backtest without provider credentials."""
import argparse
import json
import math
from pathlib import Path

from pipeline import evaluate, evaluate_panel


ROOT = Path(__file__).resolve().parent


def check_equal(actual, expected, path):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Different fields at {path}")
        for key, value in expected.items():
            check_equal(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Different list length at {path}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            check_equal(left, right, f"{path}[{index}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8):
            raise ValueError(f"Different number at {path}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"Different value at {path}: {actual} != {expected}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=ROOT / "examples" / "feature-matrix.json")
    parser.add_argument("--evidence", type=Path, default=ROOT / "examples" / "backtest-evidence.json")
    parser.add_argument("--snapshot", type=Path, default=ROOT / "examples" / "live-snapshot.json")
    args = parser.parse_args(argv)
    matrix = json.loads(args.matrix.read_text())["exchanges"]
    evidence = json.loads(args.evidence.read_text())["models"]
    snapshot = json.loads(args.snapshot.read_text())["assets"]
    replayed = []
    ticker_results, panel_results = {}, {}
    for exchange, rows_by_ticker in matrix.items():
        panel = evaluate_panel(rows_by_ticker)
        panel_results[exchange] = panel
        if panel["status"] == "validated_panel":
            replayed.append({"exchange": exchange, "kind": "exchange_panel",
                             "unit": "next_session_return", "mae": panel["mae"],
                             "baseline_mae": panel["baseline_mae"],
                             "folds": panel["backtest_rows"]})
        for ticker, rows in rows_by_ticker.items():
            result = evaluate(rows)
            ticker_results[exchange, ticker] = result
            if result["status"] == "validated":
                replayed.append({"exchange": exchange, "ticker": ticker, "kind": "ticker",
                                 "unit": "next_session_close", "mae": result["mae"],
                                 "baseline_mae": result["baseline_mae"],
                                 "folds": result["backtest_rows"]})
    check_equal(replayed, evidence, "models")
    forecast_checks = 0
    for asset in snapshot:
        exchange, ticker, status = asset["exchange"], asset["ticker"], asset["status"]
        if status == "validated":
            actual = ticker_results[exchange, ticker]["forecast"]
        elif status == "validated_panel":
            actual = panel_results[exchange]["forecasts"][ticker]
        else:
            continue
        check_equal(actual, asset["forecast"], f"forecast.{exchange}.{ticker}")
        forecast_checks += 1
    print(f"Verified {len(replayed)} models, {sum(len(m['folds']) for m in replayed)} folds, "
          f"and {forecast_checks} current model forecasts")


if __name__ == "__main__":
    main()
