import sys
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from pathlib import Path
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import (actor_dataset, bar_ready_for_forecast, evaluate, evaluate_panel, features, fit, issue_timing, load_local_keys, main, matches_asset, normalize_social, request_json, score_cohorts, sentiment,
                      setup_status, update_forecast_log, validate_config)


class PipelineTests(unittest.TestCase):
    def test_read_requests_retry_without_reposting_paid_jobs(self):
        class GoodResponse:
            def raise_for_status(self):
                pass
            def json(self):
                return {"ok": True}
        with patch("pipeline.requests.request", side_effect=[requests.ConnectionError("temporary"), GoodResponse()]) as call, \
             patch("pipeline.time.sleep"):
            self.assertEqual(request_json("GET", "https://example.test"), {"ok": True})
            self.assertEqual(call.call_count, 2)
        with patch("pipeline.requests.request", side_effect=requests.ConnectionError("temporary")) as call:
            with self.assertRaises(requests.ConnectionError):
                request_json("POST", "https://example.test")
            self.assertEqual(call.call_count, 1)

    def test_apify_run_id_is_persisted_and_reused(self):
        calls = []
        def fake_request(method, url, **kwargs):
            calls.append((method, url))
            if method == "POST":
                return {"data": {"id": "run123"}}
            if url.endswith("/dataset/items"):
                return [{"text": "sample"}]
            return {"data": {"status": "SUCCEEDED"}}
        with tempfile.TemporaryDirectory() as tmp, patch("pipeline.request_json", side_effect=fake_request):
            path = Path(tmp) / "state.json"
            first_result = actor_dataset("actors", "owner~actor", {"query": "asset"}, "test-token", path)
            second_result = actor_dataset("actors", "owner~actor", {"query": "asset"}, "test-token", path)
            self.assertEqual(sum(method == "POST" for method, _ in calls), 1)
            self.assertFalse(first_result[2])
            self.assertTrue(second_result[2])
            self.assertEqual(first_result[1], "run123")

    def test_local_env_reads_only_expected_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("APIFY_TOKEN='local-test-token'\nEXA_API_KEY=local-test-key\nBAD_KEY=ignored\n")
            previous = {key: os.environ.get(key) for key in ("APIFY_TOKEN", "EXA_API_KEY", "BAD_KEY")}
            try:
                for key in ("APIFY_TOKEN", "EXA_API_KEY", "BAD_KEY"):
                    os.environ.pop(key, None)
                load_local_keys(path)
                self.assertEqual(os.environ["APIFY_TOKEN"], "local-test-token")
                self.assertEqual(os.environ["EXA_API_KEY"], "local-test-key")
                self.assertNotIn("BAD_KEY", os.environ)
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

    def test_preflight_rejects_unconfigured_source_before_network(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "config.example.json").read_text())
        config["exchanges"]["HK"]["sources"]["Telegram"]["actor_id"] = "REPLACE_ME"
        with self.assertRaisesRegex(ValueError, "Telegram"):
            validate_config(config, require_live=True)
        status = setup_status(config)
        self.assertFalse(status["ready_to_fetch"])
        self.assertFalse(status["sources_configured"]["HK/Telegram"])

    def test_normalization_requires_timestamp_and_retains_engagement(self):
        raw = {"createdAt": "2026-12-20T10:00:00Z", "text": "Strong growth buy",
               "likes": "1,200", "author": {"followers": 50}}
        post = normalize_social(raw, "HK", "LIHKG", "0700.HK")
        self.assertEqual(post["likes"], 1200)
        self.assertEqual(post["followers"], 50)
        self.assertGreater(post["sentiment"], 0)
        self.assertIsNone(normalize_social({"text": "buy"}, "HK", "LIHKG", "0700.HK"))

    def test_channel_subscribers_are_not_author_followers(self):
        post = normalize_social({"date": "2026-12-20T10:00:00Z", "text": "buy",
                                 "subscribers": 12345}, "HK", "Telegram", "0700.HK")
        self.assertIsNone(post["followers"])
        self.assertEqual(post["channel_subscribers"], 12345)

    def test_documented_apify_actor_outputs(self):
        naver = {"type": "post", "stockCode": "005930", "writtenAt": "2026-11-08T15:29:55+09:00",
                 "text": "상승 호재", "likes": 1, "views": 30}
        lihkg = {"created_at": "2026-11-08T06:00:00Z", "own_text": "看好 買入",
                 "like_count": 5, "thread_url": "https://lihkg.com/thread/1"}
        self.assertEqual(normalize_social(naver, "KR", "Naver Finance", "005930.KS")["views"], 30)
        self.assertEqual(normalize_social(lihkg, "HK", "LIHKG", "0700.HK")["likes"], 5)
        self.assertGreater(sentiment("看好 買入"), 0)
        self.assertIsNone(normalize_social({"type": "notice", "text": "No posts",
                                            "date": "2026-11-08T06:00:00Z"}, "KR", "Naver Finance", "005930.KS"))

    def test_telegram_ticker_match_avoids_naver_news_prefix(self):
        asset = {"match_terms": ["네이버", "035420"]}
        self.assertFalse(matches_asset("Naver news: Samsung earnings", asset))
        self.assertTrue(matches_asset("네이버 주가 상승", asset))
        self.assertFalse(matches_asset("0354200 unrelated", asset))

    def test_cutoff_excludes_post_after_close(self):
        ec = {"timezone": "Asia/Hong_Kong", "close_time": "16:00", "sources": {"LIHKG": {}, "Futu": {}}}
        bars = [{"ticker": "0700.HK", "date": "2026-12-21", "close": 100},
                {"ticker": "0700.HK", "date": "2026-12-22", "close": 101}]
        social = [{"ticker": "0700.HK", "source": "LIHKG", "timestamp": "2026-12-21T08:01:00+00:00",
                   "sentiment": 1, "likes": 0, "reposts": 0}]
        rows = features(bars, social, [], ec, "0700.HK")
        self.assertEqual(rows[0]["mentions"], 0)
        self.assertEqual(rows[1]["mentions"], 1)

    def test_old_bar_is_not_forecast_after_current_market_close(self):
        ec = {"timezone": "Asia/Seoul", "close_time": "15:30"}
        before = datetime(2026, 12, 29, 5, 0, tzinfo=timezone.utc)
        after = datetime(2026, 12, 29, 7, 0, tzinfo=timezone.utc)
        self.assertTrue(bar_ready_for_forecast("2026-12-28", ec, before))
        self.assertFalse(bar_ready_for_forecast("2026-12-28", ec, after))
        self.assertTrue(bar_ready_for_forecast("2026-12-29", ec, after))

    def test_issued_forecasts_disclose_target_day_timing(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "config.example.json").read_text())
        record = {"exchange": "HK", "actual_date": "2026-12-29",
                  "issued_utc": "2026-12-28T13:46:45+00:00"}
        self.assertEqual(issue_timing(record, config), "Before target day")
        record["issued_utc"] = "2026-12-29T07:15:40+00:00"
        self.assertEqual(issue_timing(record, config), "Target day, before close")
        record["issued_utc"] = "2026-12-29T08:15:40+00:00"
        self.assertEqual(issue_timing(record, config), "After target close")

    def test_scored_cohorts_do_not_count_revisions_as_new_assets(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "config.example.json").read_text())
        records = []
        for ticker, actual, first, latest in (("A.HK", 110, 106, 109),
                                               ("B.HK", 90, 110, 95)):
            for kind, predicted, issued in (("unchanged_close_baseline", 100, "2026-12-28T13:00:00Z"),
                                            ("validated_ridge_ticker", first, "2026-12-29T07:00:00Z"),
                                            ("validated_ridge_ticker", latest, "2026-12-29T07:30:00Z")):
                records.append({"exchange": "HK", "ticker": ticker, "base_date": "2026-12-28",
                                "actual_date": "2026-12-29", "issued_utc": issued,
                                "prediction_kind": kind, "base_close": 100,
                                "actual_next_close": actual, "absolute_error": abs(predicted - actual),
                                "baseline_absolute_error": abs(100 - actual)})
        cohorts = score_cohorts(records, config)
        self.assertEqual([c["cohort"] for c in cohorts],
                         ["Issued baseline", "First model", "Latest model"])
        self.assertEqual([c["assets"] for c in cohorts], [2, 2, 2])
        self.assertAlmostEqual(cohorts[0]["model_mape"], .1)
        self.assertAlmostEqual(cohorts[1]["model_mape"], .12)
        self.assertAlmostEqual(cohorts[2]["model_mape"], .03)
        self.assertEqual([c["beats_baseline"] for c in cohorts], [None, 1, 2])

    def test_no_validation_with_price_only_history(self):
        rows = [{"x": [0.0, 0.0], "bar": {"close": 100 + i, "date": "2026-01-01"},
                 "mentions": int(i >= 35)} for i in range(45)]
        result = evaluate(rows)
        self.assertEqual(result["status"], "insufficient_sentiment_history")

    def test_walk_forward_has_required_test_count(self):
        rows = [{"x": [float(i % 4), float(i % 3)],
                 "bar": {"close": 100 + i * .2, "date": "2026-01-01"}, "mentions": 1}
                for i in range(46)]
        result = evaluate(rows)
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["test_count"], 15)
        self.assertTrue(result["forecast"] > 0)
        folds = result["backtest_rows"]
        self.assertEqual(len(folds), result["test_count"])
        self.assertTrue(all(f["latest_training_target_date"] <= f["base_date"] for f in folds))
        self.assertAlmostEqual(result["mae"], sum(abs(f["predicted_close"] - f["actual_close"])
                                                   for f in folds) / len(folds))

    def test_historical_validation_remains_when_latest_session_has_no_posts(self):
        rows = [{"x": [float(i % 4), float(i % 3)],
                 "bar": {"close": 100 + i * .2, "date": f"2026-01-{i + 1:02d}"},
                 "mentions": int(i < 45)} for i in range(46)]
        result = evaluate(rows)
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["test_count"], 15)

    def test_panel_backtest_uses_later_dates_and_reports_ticker_tests(self):
        rows = {}
        for ticker in ("0700.HK", "9988.HK"):
            rows[ticker] = [{"x": [float(i % 4), float(i % 3)],
                             "bar": {"close": 100 + i * .2, "date": f"2026-01-{i + 1:02d}"},
                             "mentions": 1} for i in range(30)]
        result = evaluate_panel(rows, min_train_rows=20, min_train_dates=10,
                                min_test_dates=8, min_test_rows=16)
        self.assertEqual(result["status"], "validated_panel")
        self.assertGreaterEqual(result["test_dates"], 8)
        self.assertEqual(result["test_count"], sum(result["ticker_tests"].values()))
        self.assertEqual(set(result["forecasts"]), set(rows))
        folds = result["backtest_rows"]
        self.assertEqual(len(folds), result["test_count"])
        self.assertTrue(all(f["latest_training_target_date"] <= f["base_date"] for f in folds))
        self.assertAlmostEqual(result["mae"], sum(abs(f["predicted_return"] - f["actual_return"])
                                                   for f in folds) / len(folds))

    def test_panel_first_fold_does_not_train_on_future_spike(self):
        rows = {ticker: [{"x": [1.0, 0.0], "bar": {"close": 100 if i < 3 else 1000,
                                                    "date": f"2026-01-0{i + 1}"}, "mentions": 1}
                         for i in range(4)] for ticker in ("0700.HK", "9988.HK")}
        trained_targets = []
        def recording_fit(labeled, alpha=10.0):
            trained_targets.append([target for _, target in labeled])
            return fit(labeled, alpha)
        with patch("pipeline.fit", side_effect=recording_fit):
            evaluate_panel(rows, min_train_rows=2, min_train_dates=1,
                           min_test_dates=1, min_test_rows=1)
        self.assertTrue(trained_targets)
        self.assertEqual(trained_targets[0], [0.0, 0.0])

    def test_forecast_log_freezes_forecast_and_scores_later_bar(self):
        snap = {"generated_utc": "2026-12-20T09:00:00+00:00", "assets": [
            {"ticker": "0700.HK", "exchange": "HK", "status": "validated",
             "forecast": 105, "last_close": 100, "last_bar_date": "2026-12-20",
             "current_price": 100, "baseline_next_close": 100, "price_as_of": "2026-12-20"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forecast_log.json"
            update_forecast_log(snap, [], path)
            snap["assets"][0]["forecast"] = 999
            update_forecast_log(snap, [{"ticker": "0700.HK", "date": "2026-12-21", "close": 104}], path)
            records = json.loads(path.read_text())
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["predicted_next_close"], 105)
            self.assertEqual(records[0]["absolute_error"], 1)

    def test_baseline_is_logged_when_sentiment_history_is_short(self):
        snap = {"generated_utc": "2026-12-20T09:00:00+00:00", "assets": [
            {"ticker": "9988.HK", "exchange": "HK", "status": "insufficient_sentiment_history",
             "current_price": 82, "baseline_next_close": 82, "price_as_of": "2026-12-20"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forecast_log.json"
            update_forecast_log(snap, [], path)
            row = json.loads(path.read_text())[0]
            self.assertEqual(row["prediction_kind"], "unchanged_close_baseline")
            self.assertEqual(row["predicted_next_close"], 82)

    def test_later_model_forecast_keeps_issued_baseline(self):
        snap = {"generated_utc": "2026-12-28T15:00:00+00:00", "assets": [{
            "ticker": "0700.HK", "exchange": "HK", "status": "validated_panel",
            "forecast": 105, "current_price": 100, "baseline_next_close": 100,
            "price_as_of": "2026-12-28"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forecast_log.json"
            path.write_text(json.dumps([{"ticker": "0700.HK", "exchange": "HK", "base_date": "2026-12-28",
                                         "predicted_next_close": 100, "prediction_kind": "unchanged_close_baseline",
                                         "base_close": 100}]))
            update_forecast_log(snap, [], path)
            records = json.loads(path.read_text())
            self.assertEqual(len(records), 2)
            self.assertEqual({r["prediction_kind"] for r in records},
                             {"unchanged_close_baseline", "validated_ridge_panel"})

    def test_forecast_revision_is_recorded_only_before_outcome(self):
        snap = {"generated_utc": "2026-12-28T09:00:00+00:00", "assets": [{
            "ticker": "0700.HK", "exchange": "HK", "status": "validated_panel",
            "forecast": 105, "current_price": 100, "baseline_next_close": 100,
            "price_as_of": "2026-12-28"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forecast_log.json"
            update_forecast_log(snap, [], path)
            snap["assets"][0]["forecast"] = 106
            update_forecast_log(snap, [], path)
            self.assertEqual(len(json.loads(path.read_text())), 2)
            snap["assets"][0]["forecast"] = 107
            update_forecast_log(snap, [{"ticker": "0700.HK", "date": "2026-12-29", "close": 104}], path)
            records = json.loads(path.read_text())
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r["actual_next_close"] == 104 for r in records))

    def test_score_refreshes_prices_without_social_or_news_calls(self):
        config = Path(__file__).resolve().parents[1] / "config.example.json"
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "forecast_log.json").write_text(json.dumps([{
                "ticker": "0700.HK", "exchange": "HK", "base_date": "2026-12-28",
                "predicted_next_close": 105, "base_close": 100}]))
            newer = [{"ticker": "0700.HK", "date": "2026-12-29", "close": 104}]
            with patch("pipeline.fetch_prices", return_value=newer), \
                 patch("pipeline.fetch_social", side_effect=AssertionError("social fetched")), \
                 patch("pipeline.fetch_news", side_effect=AssertionError("news fetched")):
                main(["score", "--config", str(config), "--data", str(data)])
            row = json.loads((data / "forecast_log.json").read_text())[0]
            self.assertEqual(row["actual_date"], "2026-12-29")
            self.assertEqual(row["absolute_error"], 1)


if __name__ == "__main__":
    unittest.main()
