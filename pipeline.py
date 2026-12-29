"""Social/news sentiment to next-session close forecast; Python 3.11+."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parent
POS = set("gain gains rose rises rally rallies bullish buy beat beats growth strong upgrade up".split())
NEG = set("loss losses fell falls drop drops bearish sell miss misses weak downgrade down".split())
POS_PHRASES = ("看好", "利好", "買入", "上升", "升市", "破頂", "盈利", "上漲", "上涨", "상승", "호재", "매수", "급등")
NEG_PHRASES = ("看淡", "利淡", "沽出", "下跌", "跌市", "蝕錢", "虧損", "亏损", "하락", "악재", "매도", "급락")
FIELDS = ("timestamp", "createdAt", "created_at", "writtenAt", "date", "publishedAt", "publishedDate")
TEXT = ("own_text", "text", "content", "body", "message", "title")


def load_local_keys(path=ROOT / ".env"):
    """Read only the two expected keys; never execute file contents."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in ("APIFY_TOKEN", "EXA_API_KEY") or os.environ.get(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if value:
            os.environ[key] = value


def iso_dt(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / (1000 if value > 1e11 else 1), timezone.utc)
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return d.astimezone(timezone.utc) if d.tzinfo else None
    except (ValueError, TypeError):
        return None


def first(item, keys, default=None):
    for key in keys:
        value = item.get(key)
        if value not in (None, ""):
            return value
    return default


def number(value):
    try:
        return max(0, float(str(value).replace(",", "")))
    except (ValueError, TypeError):
        return 0.0


def optional_number(value):
    return None if value in (None, "") else number(value)


def sentiment(text):
    words = re.findall(r"[\w가-힣]+", text.lower())
    pos = sum(w in POS for w in words)
    neg = sum(w in NEG for w in words)
    pos += sum(text.count(term) for term in POS_PHRASES)
    neg += sum(text.count(term) for term in NEG_PHRASES)
    return (pos - neg) / (pos + neg) if pos + neg else 0.0


def normalize_social(item, exchange, source, ticker):
    if item.get("_mock") or item.get("_dataQuality") == "diagnostic" or item.get("postType") == "itemNewsPrice":
        return None
    stamp = iso_dt(first(item, FIELDS))
    body = str(first(item, TEXT, "")).strip()
    if not stamp or not body:
        return None
    author = item.get("author") if isinstance(item.get("author"), dict) else {}
    engagement = item.get("engagement") if isinstance(item.get("engagement"), dict) else {}
    if item.get("type") == "notice" or item.get("kind") == "channel_meta":
        return None
    return {"timestamp": stamp.isoformat(), "exchange": exchange, "source": source,
            "ticker": ticker, "text": body, "url": first(item, ("url", "link", "postUrl", "thread_url"), ""),
            "likes": number(first(item, ("likes", "likeCount", "like_count"), engagement.get("likes"))),
            "reposts": number(first(item, ("reposts", "shares", "retweets"), engagement.get("shares"))),
            "views": number(first(item, ("views", "viewCount"), engagement.get("views"))),
            "followers": optional_number(first(item, ("followers", "followerCount"), author.get("followers"))),
            "channel_subscribers": optional_number(first(item, ("subscribers", "channelSubscribers"))),
            "sentiment": sentiment(body)}


def matches_asset(text, asset):
    for term in asset.get("match_terms", []):
        if term == "阿里" and not re.search(r"股票|股價|股市|晶片|電商|科技|騰訊|百度|字節|業務|AI|阿里巴巴", text, re.IGNORECASE):
            continue
        if re.search(r"[A-Za-z0-9]", term):
            if re.search(r"(?<![\w])" + re.escape(term) + r"(?![\w])", text, re.IGNORECASE):
                return True
        elif term in text:
            return True
    return False


def request_json(method, url, timeout=90, **kwargs):
    attempts = 3 if method.upper() == "GET" else 1
    for attempt in range(attempts):
        try:
            response = requests.request(method, url, timeout=timeout, **kwargs)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
            time.sleep(attempt + 1)


def actor_dataset(kind, api_id, actor_input, token, state_path):
    """Start once, persist the run ID, then poll and read its dataset."""
    base = f"https://api.apify.com/v2/{kind}/{api_id}"
    fingerprint = hashlib.sha256(json.dumps([base, actor_input], sort_keys=True,
                                         ensure_ascii=False).encode()).hexdigest()
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    reused = fingerprint in state
    if reused:
        run_id = state[fingerprint]
    else:
        result = request_json("POST", base + "/runs", headers={"Authorization": f"Bearer {token}"},
                              json=actor_input)
        run_id = result["data"]["id"]
        state[fingerprint] = run_id
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2))
    headers = {"Authorization": f"Bearer {token}"}
    for _ in range(40):
        run = request_json("GET", f"https://api.apify.com/v2/actor-runs/{run_id}",
                           headers=headers, params={"waitForFinish": 30})["data"]
        if run["status"] == "SUCCEEDED":
            rows = request_json("GET", f"https://api.apify.com/v2/actor-runs/{run_id}/dataset/items",
                                headers=headers, params={"format": "json", "limit": 1000})
            if not isinstance(rows, list):
                raise RuntimeError(f"Apify run {run_id} returned a non-list dataset")
            return rows, run_id, reused
        if run["status"] in ("FAILED", "TIMED-OUT", "ABORTED"):
            raise RuntimeError(f"Apify run {run_id} ended with {run['status']}")
    raise RuntimeError(f"Apify run {run_id} is still active; rerun to resume it")


def render_template(value, context):
    if isinstance(value, str):
        return value.format(**context)
    if isinstance(value, list):
        return [render_template(v, context) for v in value]
    if isinstance(value, dict):
        return {k: render_template(v, context) for k, v in value.items()}
    return value


def validate_config(config, require_live=False):
    if not isinstance(config.get("lookback_days"), int) or config["lookback_days"] < 10:
        raise ValueError("lookback_days must be at least 10")
    if not isinstance(config.get("news_results_per_asset"), int) or config["news_results_per_asset"] < 1:
        raise ValueError("news_results_per_asset must be positive")
    for exchange in ("HK", "KR"):
        ec = config.get("exchanges", {}).get(exchange)
        if not ec or len(ec.get("assets", [])) < 5 or len(ec.get("sources", {})) < 2:
            raise ValueError(f"{exchange} needs five assets and two social sources")
        tickers = [asset.get("ticker") for asset in ec["assets"]]
        if len(set(tickers)) != len(tickers):
            raise ValueError(f"{exchange} has duplicate tickers")
        for source, actor in ec["sources"].items():
            identifier = actor.get("actor_id") or actor.get("task_id")
            if not identifier or identifier.startswith("REPLACE_"):
                if require_live:
                    raise ValueError(f"Configure Apify Actor or task ID for {exchange}/{source} before fetch")
            if not isinstance(actor.get("input"), dict):
                raise ValueError(f"{exchange}/{source} needs an input object")
    if require_live:
        for key in ("APIFY_TOKEN", "EXA_API_KEY"):
            if not os.environ.get(key):
                raise RuntimeError(f"Set {key} in .env or the environment before fetch")


def setup_status(config):
    """Return setup state without returning secret values."""
    keys = {key: bool(os.environ.get(key)) for key in ("APIFY_TOKEN", "EXA_API_KEY")}
    sources = {f"{exchange}/{source}": bool((actor.get("actor_id") or actor.get("task_id")) and
               not (actor.get("actor_id") or actor.get("task_id")).startswith("REPLACE_"))
               for exchange, ec in config["exchanges"].items() for source, actor in ec["sources"].items()}
    return {"keys_present": keys, "sources_configured": sources,
            "ready_to_fetch": all(keys.values()) and all(sources.values())}


def fetch_social(config, now, state_path=None):
    token = os.environ.get("APIFY_TOKEN")
    if not token:
        raise RuntimeError("APIFY_TOKEN is required for fetch")
    rows, audit, cache = [], [], {}
    state_path = state_path or ROOT / "data" / "apify_state.json"
    since = (now - timedelta(days=config["lookback_days"])).date().isoformat()
    since_us = (now - timedelta(days=config["lookback_days"])).strftime("%m/%d/%y")
    until = now.date().isoformat()
    for exchange, ec in config["exchanges"].items():
        for asset in ec["assets"]:
            for source, actor in ec["sources"].items():
                identifier = actor.get("actor_id") or actor.get("task_id")
                if not identifier or identifier.startswith("REPLACE_"):
                    raise RuntimeError(f"Configure Apify Actor or task ID for {exchange}/{source}")
                context = {"query": " OR ".join(asset["aliases"]), "ticker": asset["ticker"],
                           "ticker_code": asset["ticker"].split(".")[0], "name": asset["name"],
                           "local_name": asset.get("local_name", asset["name"]),
                           "since": since, "since_us": since_us, "until": until}
                kind = "actors" if actor.get("actor_id") else "actor-tasks"
                api_id = identifier.replace("/", "~") if kind == "actors" else identifier
                actor_input = render_template(actor["input"], context)
                cache_key = (kind, api_id, json.dumps(actor_input, ensure_ascii=False, sort_keys=True))
                reused = cache_key in cache
                if reused:
                    data, run_id = cache[cache_key]
                else:
                    data, run_id, resumed = actor_dataset(kind, api_id, actor_input, token, state_path)
                    reused = resumed
                    cache[cache_key] = (data, run_id)
                if not isinstance(data, list):
                    raise RuntimeError(f"Unexpected Apify output for {exchange}/{source}")
                subscribers = next((number(raw.get("subscribers")) for raw in data if isinstance(raw, dict)
                                    and raw.get("kind") == "channel_meta"), 0)
                good = [x for raw in data if isinstance(raw, dict)
                        if not actor.get("match_text") or matches_asset(" ".join(str(raw.get(k) or "")
                                                                         for k in ("title", "own_text", "text", "content", "body", "message")), asset)
                        if (x := normalize_social({**raw, "subscribers": subscribers} if subscribers else raw,
                                                 exchange, source, asset["ticker"]))
                        and iso_dt(x["timestamp"]) >= now - timedelta(days=config["lookback_days"])
                        and iso_dt(x["timestamp"]) <= now]
                rows.extend(good)
                audit.append({"exchange": exchange, "ticker": asset["ticker"], "source": source,
                              "raw": len(data), "accepted": len(good), "actor_or_task_id": identifier,
                              "actor_run_reused": reused, "run_id": run_id})
    return rows, audit


def fetch_news(config, now):
    key = os.environ.get("EXA_API_KEY")
    if not key:
        raise RuntimeError("EXA_API_KEY is required for fetch")
    rows = []
    start = (now - timedelta(days=config["lookback_days"])).date().isoformat()
    for exchange, ec in config["exchanges"].items():
        for asset in ec["assets"]:
            result = request_json("POST", "https://api.exa.ai/search", headers={"Authorization": f"Bearer {key}"},
                                  json={"query": f"{asset['name']} {asset['ticker']} stock company earnings market news",
                                        "numResults": config["news_results_per_asset"],
                                        "startPublishedDate": f"{start}T00:00:00.000Z",
                                        "contents": {"highlights": {"maxCharacters": 500}}})
            for item in result.get("results", []):
                stamp = iso_dt(item.get("publishedDate"))
                if not stamp or stamp < now - timedelta(days=config["lookback_days"]) or stamp > now:
                    continue
                body = " ".join([str(item.get("title") or ""),
                                 " ".join(item.get("highlights") or [])]).strip()
                if body:
                    rows.append({"timestamp": stamp.isoformat(), "exchange": exchange,
                                 "source": "Exa", "ticker": asset["ticker"], "text": body,
                                 "url": item.get("url", ""), "sentiment": sentiment(body)})
    return rows


def fetch_prices(config):
    rows = []
    for exchange, ec in config["exchanges"].items():
        for asset in ec["assets"]:
            ticker = asset["ticker"]
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
            data = request_json("GET", url, params={"range": "6mo", "interval": "1d"},
                                headers={"User-Agent": "Mozilla/5.0 sentiment-research/1.0"})
            results = data.get("chart", {}).get("result") or []
            if not results:
                raise RuntimeError(f"No market bars for {ticker}: {data.get('chart', {}).get('error')}")
            obj = results[0]
            quote = obj["indicators"]["quote"][0]
            for i, ts in enumerate(obj.get("timestamp", [])):
                close = quote["close"][i]
                if close is None or close <= 0:
                    continue
                local = datetime.fromtimestamp(ts, timezone.utc).astimezone(ZoneInfo(ec["timezone"]))
                now_local = datetime.now(ZoneInfo(ec["timezone"]))
                close_h, close_m = map(int, ec["close_time"].split(":"))
                if local.date() == now_local.date() and (now_local.hour, now_local.minute) < (close_h, close_m):
                    continue
                rows.append({"exchange": exchange, "ticker": ticker, "date": local.date().isoformat(),
                             "close": float(close), "high": quote["high"][i], "low": quote["low"][i],
                             "volume": quote["volume"][i]})
    return rows


def merge_rows(path, incoming, key_fields):
    old = json.loads(path.read_text()) if path.exists() else []
    merged = {tuple(str(row.get(k, "")) for k in key_fields): row for row in old + incoming}
    values = sorted(merged.values(), key=lambda x: (x.get("ticker", ""), x.get("timestamp", x.get("date", ""))))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2))
    return values


def features(bars, social, news, ec, ticker):
    bars = sorted((b for b in bars if b["ticker"] == ticker), key=lambda x: x["date"])
    tz = ZoneInfo(ec["timezone"])
    hh, mm = map(int, ec["close_time"].split(":"))
    all_posts = [(iso_dt(p["timestamp"]), p) for p in social if p["ticker"] == ticker]
    all_news = [(iso_dt(p["timestamp"]), p) for p in news if p["ticker"] == ticker]
    result = []
    for i, bar in enumerate(bars):
        date = datetime.fromisoformat(bar["date"])
        cutoff = date.replace(hour=hh, minute=mm, tzinfo=tz).astimezone(timezone.utc)
        prior = (datetime.fromisoformat(bars[i - 1]["date"]).replace(hour=hh, minute=mm, tzinfo=tz)
                 .astimezone(timezone.utc) if i else cutoff - timedelta(days=4))
        sp = [p for t, p in all_posts if t and prior < t <= cutoff]
        np = [p for t, p in all_news if t and prior < t <= cutoff]
        by_source = Counter(p["source"] for p in sp)
        scores = [p["sentiment"] for p in sp]
        weighted = [p["sentiment"] * (1 + math.log1p(p.get("likes", 0) + p.get("reposts", 0))) for p in sp]
        returns = [bars[j]["close"] / bars[j - 1]["close"] - 1 for j in range(max(1, i - 4), i + 1)]
        feat = [math.log1p(len(sp)), statistics.mean(scores) if scores else 0,
                statistics.mean(weighted) if weighted else 0, math.log1p(len(np)),
                statistics.mean([p["sentiment"] for p in np]) if np else 0,
                bar["close"] / bars[i - 1]["close"] - 1 if i else 0,
                bar["close"] / bars[max(0, i - 3)]["close"] - 1,
                statistics.pstdev(returns) if len(returns) > 1 else 0]
        feat += [math.log1p(by_source.get(s, 0)) for s in ec["sources"]]
        result.append({"bar": bar, "x": feat, "mentions": len(sp), "sentiment": feat[1],
                       "news_count": len(np), "sources": dict(by_source), "cutoff_utc": cutoff.isoformat()})
    return result


def solve(a, b):
    n = len(b)
    matrix = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(matrix[i][col]))
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        if abs(matrix[col][col]) < 1e-12:
            raise ValueError("Singular model matrix")
        scale = matrix[col][col]
        matrix[col] = [v / scale for v in matrix[col]]
        for row in range(n):
            if row != col:
                factor = matrix[row][col]
                matrix[row] = [x - factor * y for x, y in zip(matrix[row], matrix[col])]
    return [row[-1] for row in matrix]


def fit(rows, alpha=10.0):
    xs = [r[0] for r in rows]
    ys = [r[1] for r in rows]
    means = [statistics.mean(col) for col in zip(*xs)]
    scales = [statistics.pstdev(col) or 1.0 for col in zip(*xs)]
    design = [[1.0] + [(v - m) / s for v, m, s in zip(x, means, scales)] for x in xs]
    n = len(design[0])
    gram = [[sum(x[i] * x[j] for x in design) + (alpha if i == j and i else 0)
             for j in range(n)] for i in range(n)]
    rhs = [sum(x[i] * y for x, y in zip(design, ys)) for i in range(n)]
    return solve(gram, rhs), means, scales


def predict(model, x):
    beta, means, scales = model
    return beta[0] + sum(b * (v - m) / s for b, v, m, s in zip(beta[1:], x, means, scales))


def model_x(x):
    """Exclude engagement measured after publication and source-specific count shifts."""
    return [x[i] for i in (0, 1, 3, 4, 5, 6, 7)] if len(x) >= 8 else x


def evaluate(rows, min_train=30, min_tests=8):
    active = [i for i in range(len(rows) - 1) if rows[i]["mentions"] > 0]
    if len(active) < min_train + min_tests:
        return {"status": "insufficient_sentiment_history", "labeled": len(active),
                "required": min_train + min_tests}
    labeled = [(model_x(rows[i]["x"]), rows[i + 1]["bar"]["close"] / rows[i]["bar"]["close"] - 1)
               for i in active]
    errors, baseline, backtest_rows = [], [], []
    for k in range(min_train, len(labeled)):
        i = active[k]
        model = fit(labeled[:k])
        base_price = rows[i]["bar"]["close"]
        target = rows[i + 1]["bar"]["close"]
        predicted = base_price * (1 + predict(model, model_x(rows[i]["x"])))
        errors.append(abs(predicted - target))
        baseline.append(abs(base_price - target))
        backtest_rows.append({"base_date": rows[i]["bar"]["date"],
                              "target_date": rows[i + 1]["bar"]["date"],
                              "train_count": k,
                              "latest_training_target_date": rows[active[k - 1] + 1]["bar"]["date"],
                              "base_close": base_price, "predicted_close": predicted,
                              "actual_close": target, "baseline_close": base_price})
    model = fit(labeled)
    last = rows[-1]
    forecast = last["bar"]["close"] * (1 + predict(model, model_x(last["x"])))
    return {"status": "validated", "labeled": len(labeled), "test_count": len(errors),
            "mae": statistics.mean(errors), "baseline_mae": statistics.mean(baseline),
            "backtest_rows": backtest_rows,
            "forecast": forecast, "last_close": last["bar"]["close"],
            "last_bar_date": last["bar"]["date"]}


def evaluate_panel(rows_by_ticker, min_train_rows=50, min_train_dates=20,
                   min_test_dates=8, min_test_rows=20):
    """Time-ordered exchange panel backtest; train only on outcomes known at each cutoff."""
    samples = []
    for ticker, rows in rows_by_ticker.items():
        for i, row in enumerate(rows[:-1]):
            if row["mentions"] <= 0:
                continue
            next_bar = rows[i + 1]["bar"]
            samples.append({"ticker": ticker, "date": row["bar"]["date"],
                            "target_date": next_bar["date"], "x": model_x(row["x"]),
                            "y": next_bar["close"] / row["bar"]["close"] - 1})
    dates = sorted({s["date"] for s in samples})
    errors, baselines, tested_dates, ticker_tests, backtest_rows = [], [], [], Counter(), []
    for date in dates:
        train = [s for s in samples if s["date"] < date and s["target_date"] <= date]
        if len(train) < min_train_rows or len({s["date"] for s in train}) < min_train_dates:
            continue
        test = [s for s in samples if s["date"] == date]
        model = fit([(s["x"], s["y"]) for s in train])
        tested_dates.append(date)
        for sample in test:
            predicted = predict(model, sample["x"])
            errors.append(abs(predicted - sample["y"]))
            baselines.append(abs(sample["y"]))
            ticker_tests[sample["ticker"]] += 1
            backtest_rows.append({"ticker": sample["ticker"], "base_date": date,
                                  "target_date": sample["target_date"],
                                  "train_count": len(train),
                                  "latest_training_target_date": max(s["target_date"] for s in train),
                                  "predicted_return": predicted, "actual_return": sample["y"],
                                  "baseline_return": 0.0})
    summary = {"status": "insufficient_panel_history", "labeled": len(samples),
               "observed_dates": len(dates), "test_dates": len(tested_dates),
               "test_count": len(errors), "ticker_tests": dict(ticker_tests)}
    if len(tested_dates) < min_test_dates or len(errors) < min_test_rows:
        return summary
    final_model = fit([(s["x"], s["y"]) for s in samples])
    forecasts = {}
    for ticker, rows in rows_by_ticker.items():
        if rows:
            last = rows[-1]
            forecasts[ticker] = last["bar"]["close"] * (1 + predict(final_model, model_x(last["x"])))
    summary.update({"status": "validated_panel", "mae": statistics.mean(errors),
                    "baseline_mae": statistics.mean(baselines), "forecasts": forecasts,
                    "backtest_rows": backtest_rows})
    return summary


def bar_ready_for_forecast(bar_date, ec, now_utc):
    """Avoid issuing from yesterday's bar after today's scheduled market close."""
    local = now_utc.astimezone(ZoneInfo(ec["timezone"]))
    bar_day = date.fromisoformat(bar_date)
    close_h, close_m = map(int, ec["close_time"].split(":"))
    if bar_day > local.date():
        return False
    return not (bar_day < local.date() and local.weekday() < 5 and
                (local.hour, local.minute) >= (close_h, close_m))


def issue_timing(record, config):
    """Describe when a frozen forecast was issued relative to its scored session."""
    issued = iso_dt(record.get("issued_utc"))
    actual_date = record.get("actual_date")
    if not issued or not actual_date:
        return "Unknown"
    ec = config["exchanges"][record["exchange"]]
    local = issued.astimezone(ZoneInfo(ec["timezone"]))
    target_day = date.fromisoformat(actual_date)
    if local.date() < target_day:
        return "Before target day"
    if local.date() > target_day:
        return "After target day"
    close_h, close_m = map(int, ec["close_time"].split(":"))
    return "Target day, before close" if (local.hour, local.minute) < (close_h, close_m) else "After target close"


def score_cohorts(records, config):
    """Summarize scored assets once per forecast version and base date."""
    grouped = {}
    for record in records:
        if "actual_next_close" in record:
            grouped.setdefault((record["exchange"], record["base_date"]), {}).setdefault(
                record["ticker"], []).append(record)
    summaries = []
    for (exchange, base_date), tickers in sorted(grouped.items()):
        baseline = [next((r for r in rows if r.get("prediction_kind") ==
                          "unchanged_close_baseline"), None) for rows in tickers.values()]
        baseline = [r for r in baseline if r]
        models = {ticker: sorted((r for r in rows if r.get("prediction_kind") !=
                                  "unchanged_close_baseline"), key=lambda r: r.get("issued_utc", ""))
                  for ticker, rows in tickers.items()}
        models = {ticker: rows for ticker, rows in models.items() if rows}
        cohorts = []
        if baseline:
            cohorts.append(("Issued baseline", baseline))
        if models:
            cohorts.append(("First model", [rows[0] for rows in models.values()]))
            if any(len(rows) > 1 for rows in models.values()):
                cohorts.append(("Latest model", [rows[-1] for rows in models.values()]))
        for label, rows in cohorts:
            timings = {issue_timing(r, config) for r in rows}
            summaries.append({"exchange": exchange, "base_date": base_date,
                              "cohort": label, "assets": len(rows),
                              "issue_timing": next(iter(timings)) if len(timings) == 1 else "Mixed",
                              "model_mape": statistics.mean(r["absolute_error"] / r["base_close"]
                                                            for r in rows),
                              "baseline_mape": statistics.mean(r["baseline_absolute_error"] /
                                                               r["base_close"] for r in rows),
                              "beats_baseline": None if label == "Issued baseline" else
                              sum(r["absolute_error"] < r["baseline_absolute_error"] for r in rows)})
    return summaries


def make_report(config, prices, social, news, audit, output, forecast_log=None):
    sections = []
    snapshot = []
    now_utc = datetime.now(timezone.utc)
    backtest_evidence = {"generated_utc": now_utc.isoformat(), "models": []}
    feature_matrix = {"generated_utc": now_utc.isoformat(), "exchanges": {}}
    for exchange, ec in config["exchanges"].items():
        items = []
        rows_by_ticker = {asset["ticker"]: features(prices, social, news, ec, asset["ticker"])
                          for asset in ec["assets"]}
        feature_matrix["exchanges"][exchange] = {
            ticker: [{"bar": {"date": row["bar"]["date"], "close": row["bar"]["close"]},
                      "x": model_x(row["x"]), "mentions": row["mentions"]}
                     for row in rows]
            for ticker, rows in rows_by_ticker.items()}
        panel = evaluate_panel(rows_by_ticker)
        if panel["status"] == "validated_panel":
            backtest_evidence["models"].append({"exchange": exchange, "kind": "exchange_panel",
                                                "unit": "next_session_return",
                                                "mae": panel["mae"], "baseline_mae": panel["baseline_mae"],
                                                "folds": panel["backtest_rows"]})
        for asset in ec["assets"]:
            ticker = asset["ticker"]
            rows = rows_by_ticker[ticker]
            if not rows:
                continue
            last = rows[-1]
            recent = [p for p in social if p["ticker"] == ticker and
                      iso_dt(p["timestamp"]) >= now_utc - timedelta(days=config["lookback_days"])]
            count = len(recent)
            score = statistics.mean([p["sentiment"] for p in recent]) if recent else 0
            by_source = {s: sum(p["source"] == s for p in recent) for s in ec["sources"]}
            recent_news = sum(p["ticker"] == ticker and iso_dt(p["timestamp"]) >=
                              now_utc - timedelta(days=config["lookback_days"]) for p in news)
            coverage = all(by_source.values())
            result = evaluate(rows)
            if result["status"] == "validated":
                backtest_evidence["models"].append({"exchange": exchange, "ticker": ticker,
                                                    "kind": "ticker", "unit": "next_session_close",
                                                    "mae": result["mae"],
                                                    "baseline_mae": result["baseline_mae"],
                                                    "folds": result.pop("backtest_rows")})
            if result["status"] != "validated" and panel["status"] == "validated_panel":
                result = {k: v for k, v in panel.items() if k not in ("forecasts", "backtest_rows")}
                result["forecast"] = panel["forecasts"][ticker]
                result["ticker_test_count"] = panel["ticker_tests"].get(ticker, 0)
            baseline_errors = [abs(rows[i + 1]["bar"]["close"] - rows[i]["bar"]["close"])
                               for i in range(max(0, len(rows) - 21), len(rows) - 1)]
            highs = [float(r["high"]) for r in (x["bar"] for x in rows[-20:]) if r["high"] is not None]
            lows = [float(r["low"]) for r in (x["bar"] for x in rows[-20:]) if r["low"] is not None]
            result.update({"ticker": ticker, "name": asset["name"], "exchange": exchange,
                           "mentions": count, "sentiment": score,
                           "scored_posts": sum(p["sentiment"] != 0 for p in recent),
                           "recent_news": recent_news,
                           "sentiment_direction": "Bullish" if score > .1 else "Bearish" if score < -.1 else "Neutral",
                           "source_counts": by_source, "source_coverage": coverage,
                           "current_price": last["bar"]["close"], "currency": ec.get("currency", ""),
                           "baseline_next_close": last["bar"]["close"],
                           "baseline_mae_20": statistics.mean(baseline_errors) if baseline_errors else None,
                           "price_as_of": last["bar"]["date"],
                           "support": min(lows) if lows else None, "resistance": max(highs) if highs else None,
                           "position": "None (research only)"})
            if not coverage:
                result["status"] = "missing_social_source"
                result.pop("forecast", None)
            elif not last["mentions"]:
                result["status"] = "no_current_social"
                result.pop("forecast", None)
            elif not bar_ready_for_forecast(last["bar"]["date"], ec, now_utc):
                result["status"] = "awaiting_latest_price_bar"
                result.pop("forecast", None)
            elif (datetime.now(ZoneInfo(ec["timezone"])).date() -
                  datetime.fromisoformat(last["bar"]["date"]).date()).days > 5:
                result["status"] = "stale_price_bar"
                result.pop("forecast", None)
            elif result.get("forecast", 1) <= 0:
                result["status"] = "invalid_model_price"
                result.pop("forecast", None)
            result["forecast_direction"] = ("Up" if result["forecast"] > result["current_price"] else
                                            "Down" if result["forecast"] < result["current_price"] else "Flat") if "forecast" in result else "—"
            items.append(result)
            snapshot.append(result)
        items.sort(key=lambda x: (-x["mentions"], -x["sentiment"]))
        sections.append((exchange, items))
    generated = now_utc.isoformat()
    total_mentions = sum(x["mentions"] for x in snapshot)
    total_scored = sum(x["scored_posts"] for x in snapshot)
    total_news = sum(x["recent_news"] for x in snapshot)
    validated_count = sum(x["status"] in ("validated", "validated_panel") for x in snapshot)
    improved_count = sum(x["status"] in ("validated", "validated_panel") and
                         x["mae"] < x["baseline_mae"] for x in snapshot)
    style = "body{font:15px system-ui;margin:32px;max-width:1250px;color:#17202a;background:#fff}h1{font-size:26px}h2{margin-top:36px;border-bottom:2px solid #17202a;padding-bottom:8px}h3{font-size:16px;margin:28px 0 8px}.note{background:#eef2f5;padding:14px;line-height:1.5}table{border-collapse:collapse;width:100%;margin:12px 0 28px;font-size:14px}th,td{padding:9px;border-bottom:1px solid #d7dce0;text-align:right;white-space:normal}th:first-child,td:first-child{text-align:left}th{background:#f5f7f8}small{color:#53616a}figcaption{margin-bottom:12px}@media(max-width:700px){body{margin:16px}.table-wrap{overflow-x:auto}table{min-width:760px}}"
    chunks = [f"<!doctype html><html><head><meta charset='utf-8'><title>Sentiment price research</title><style>{style}</style></head><body>",
              "<h1>HK and KR sentiment price research</h1>",
              f"<small>Generated {html.escape(generated)} UTC · All prices are last completed daily bars, not live quotes.</small>",
              f"<p><strong>{len(snapshot)} assets</strong> · {total_mentions} asset-tagged social mentions · {total_scored} posts with nonzero word-list sentiment · {total_news} recent news results · {validated_count} current model forecasts with backtests · {improved_count} beat their respective baselines</p>",
              "<p class='note'>Research only. Sentiment is a transparent multilingual word-list score, not a calibrated probability. The reference next close is an unchanged-close baseline. Its 20-session MAE uses the latest 20 realized daily transitions. A ticker model needs 38 labeled bars; an exchange panel needs at least 50 training observations across 20 dates and 20 tests across 8 later dates. All folds train only on outcomes known at the test cutoff; inspect <a href='backtest-evidence.json'>each test fold</a> and the <a href='feature-matrix.json'>aggregate inputs</a>. Backtests include only days with observed social posts, so results may not generalize to quiet days. Panel validation compares return MAE with the unchanged-close baseline and may transfer across tickers; the table shows each ticker's own test count. Backtested means tested out of sample, not necessarily better than baseline. Support and resistance are 20-session low and high. Position: none.</p>"]
    for exchange, items in sections:
        chunks.append(f"<h2>{html.escape(exchange)} · ranked by social mentions, then sentiment</h2>")
        if any(x["mentions"] for x in items):
            width = 720
            height = 42 * len(items) + 45
            top = max(x["mentions"] for x in items)
            svg = [f"<figure><figcaption>Social mentions by asset · {config['lookback_days']}-day window · source: Apify Actors</figcaption><svg role='img' aria-label='Social mentions by asset' viewBox='0 0 {width} {height}' width='100%' style='max-width:720px'>"]
            for j, x in enumerate(items):
                y = j * 42 + 25
                bar_width = 460 * x["mentions"] / top
                svg.append(f"<text x='0' y='{y + 16}' font-size='13'>{html.escape(x['ticker'])}</text><rect x='115' y='{y}' width='{bar_width:.1f}' height='22' fill='#285f75'/><text x='{125 + bar_width:.1f}' y='{y + 16}' font-size='13'>{x['mentions']}</text>")
            svg.append("</svg></figure>")
            chunks.append("".join(svg))
        esc = html.escape
        fmt = lambda v: f"{v:,.2f}" if isinstance(v, (int, float)) else "—"
        chunks.append("<h3>Attention and tone</h3><div class='table-wrap'><table><thead><tr><th>Asset</th><th>Last close</th><th>Mentions</th><th>Scored posts</th><th>Score</th><th>Sentiment tone</th><th>Source counts</th><th>News</th></tr></thead><tbody>")
        for x in items:
            sources = ", ".join(f"{s}: {n}" for s, n in x["source_counts"].items())
            chunks.append("<tr>" + "".join(f"<td>{v}</td>" for v in [
                esc(x["name"]) + f" <small>{esc(x['ticker'])}</small>",
                fmt(x["current_price"]) + f" {esc(x['currency'])} <small>{esc(x['price_as_of'])}</small>",
                str(x["mentions"]), str(x["scored_posts"]), f"{x['sentiment']:+.2f}", esc(x["sentiment_direction"]), esc(sources),
                str(x["recent_news"])]) + "</tr>")
        chunks.append("</tbody></table></div>")
        chunks.append("<h3>Price levels and next session</h3><div class='table-wrap'><table><thead><tr><th>Asset</th><th>Support</th><th>Resistance</th><th>Reference next close</th><th>Baseline MAE, 20 sessions</th><th>Model next close</th><th>Direction</th><th>Position</th><th>Model validation</th></tr></thead><tbody>")
        for x in items:
            comparison = "beats baseline" if x.get("mae", float("inf")) < x.get("baseline_mae", 0) else "worse than baseline"
            validation = (f"Panel return MAE {x['mae']:.2%} / {x['baseline_mae']:.2%} baseline · {comparison} "
                          f"({x['labeled']} labeled rows, {x['test_count']} tests over {x['test_dates']} dates; {x['ticker_test_count']} ticker tests)"
                          if x["status"] == "validated_panel" else
                          f"Ticker price MAE {fmt(x['mae'])} / {fmt(x['baseline_mae'])} baseline "
                          f"· {comparison} ({x['labeled']} labeled bars, {x['test_count']} tests)" if x["status"] == "validated" else
                          f"History {x['labeled']}/{x['required']} bars" if x["status"] == "insufficient_sentiment_history" else
                          esc(x["status"].replace("_", " ")))
            chunks.append("<tr>" + "".join(f"<td>{v}</td>" for v in [
                esc(x["ticker"]), fmt(x["support"]), fmt(x["resistance"]),
                fmt(x["baseline_next_close"]), fmt(x["baseline_mae_20"]),
                fmt(x.get("forecast")), esc(x["forecast_direction"]),
                esc(x["position"]), validation]) + "</tr>")
        chunks.append("</tbody></table></div>")
    chunks.append("<h2>Social source coverage</h2><p><small>First and last accepted post dates show the observed range, not a claim that every post in the requested window was collected. A cap warning means the Actor returned its configured maximum, so older posts may be missing.</small></p>")
    chunks.append("<div class='table-wrap'><table><thead><tr><th>Asset</th><th>Source</th><th>Accepted</th><th>First post</th><th>Last post</th><th>Cap</th></tr></thead><tbody>")
    shown_sources = set()
    for row in audit:
        ticker, source = row["ticker"], row["source"]
        source_key = (row["exchange"], ticker, source)
        if source_key in shown_sources:
            continue
        shown_sources.add(source_key)
        dates = sorted(p["timestamp"][:10] for p in social if p["ticker"] == ticker and p["source"] == source)
        actor = config["exchanges"][row["exchange"]]["sources"][source]
        cap = next((actor["input"][name] for name in ("maxResults", "maxItems", "maxPostsPerChannel")
                    if name in actor["input"]), None)
        capped = any((isinstance(a.get("cap", cap), int) and a.get("cap", cap) > 0 and
                      a["raw"] >= a.get("cap", cap)) for a in audit if
                     (a["exchange"], a["ticker"], a["source"]) == source_key)
        chunks.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in
                      (ticker, source, len(dates), dates[0] if dates else "—",
                       dates[-1] if dates else "—", "Reached" if capped else "—")) + "</tr>")
    chunks.append("</tbody></table></div>")
    chunks.append("<h3>Observed engagement fields</h3><p><small>Counts cover the collected local sample. Positive counts show nonzero values; a zero may also mean the Actor omitted the field. Author followers remain null when unavailable. Telegram channel subscribers are separate from author followers.</small></p>")
    chunks.append("<div class='table-wrap'><table><thead><tr><th>Exchange / source</th><th>Posts</th><th>Positive likes</th><th>Positive reposts</th><th>Positive views</th><th>Author followers available</th><th>Channel subscribers available</th></tr></thead><tbody>")
    for exchange, ec in config["exchanges"].items():
        for source in ec["sources"]:
            posts = [p for p in social if p["exchange"] == exchange and p["source"] == source]
            values = (f"{exchange} / {source}", len(posts),
                      sum(p.get("likes", 0) > 0 for p in posts),
                      sum(p.get("reposts", 0) > 0 for p in posts),
                      sum(p.get("views", 0) > 0 for p in posts),
                      sum(p.get("followers") is not None for p in posts),
                      sum(p.get("channel_subscribers") is not None for p in posts))
            chunks.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in values) + "</tr>")
    chunks.append("</tbody></table></div>")
    records = json.loads(forecast_log.read_text()) if forecast_log and forecast_log.exists() else []
    scored = [r for r in records if "actual_next_close" in r]
    pending = len(records) - len(scored)
    chunks.append(f"<h2>Issued forecast check</h2><p><small>{len(scored)} scored · {pending} awaiting a later completed price bar. Each forecast was frozen before scoring; revisions are kept as separate records. Issue timing distinguishes forecasts made before the target day from those made during it. Percentage error is absolute error divided by its base close.</small></p>")
    if scored:
        chunks.append("<h3>Scored cohort comparison</h3><p><small>Each row counts a ticker once. First and latest model versions are separate views of the same tickers, not independent observations. The unchanged-close reference uses each ticker's base close.</small></p>")
        chunks.append("<div class='table-wrap'><table><thead><tr><th>Exchange</th><th>Base date</th><th>Version</th><th>Assets</th><th>Issue timing</th><th>Forecast error %</th><th>Unchanged-close error %</th><th>Beat unchanged close</th></tr></thead><tbody>")
        for row in score_cohorts(scored, config):
            values = (row["exchange"], row["base_date"], row["cohort"], row["assets"],
                      row["issue_timing"], f"{row['model_mape']:.2%}",
                      f"{row['baseline_mape']:.2%}",
                      "—" if row["beats_baseline"] is None else
                      f"{row['beats_baseline']}/{row['assets']}")
            chunks.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in values) + "</tr>")
        chunks.append("</tbody></table></div>")
        chunks.append("<div class='table-wrap'><table><thead><tr><th>Asset</th><th>Base date</th><th>Issued UTC</th><th>Issue timing</th><th>Kind</th><th>Predicted close</th><th>Actual close</th><th>Actual date</th><th>Error</th><th>Error %</th><th>Baseline error %</th></tr></thead><tbody>")
        for record in sorted(scored, key=lambda r: (r["exchange"], r["ticker"], r["base_date"],
                                                   r.get("prediction_kind", "unchanged_close_baseline"))):
            base = record["base_close"]
            values = (record["ticker"], record["base_date"], record.get("issued_utc", "—"),
                      issue_timing(record, config),
                      record.get("prediction_kind", "unchanged_close_baseline"),
                      f"{record['predicted_next_close']:,.2f}", f"{record['actual_next_close']:,.2f}",
                      record["actual_date"], f"{record['absolute_error']:,.2f}",
                      f"{record['absolute_error'] / base:.2%}",
                      f"{record['baseline_absolute_error'] / base:.2%}")
            chunks.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in values) + "</tr>")
        chunks.append("</tbody></table></div>")
    actor_runs = len({row.get("run_id") for row in audit if row.get("run_id")})
    chunks.append(f"<p><small>Source: configured Apify Actors, Exa search, Yahoo Finance chart daily bars. Apify runs used: {actor_runs}. Missing or stale provider data is never fabricated.</small></p></body></html>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(chunks))
    (output.parent / "snapshot.json").write_text(json.dumps({"generated_utc": generated, "assets": snapshot,
                                                               "apify_audit": audit}, ensure_ascii=False, indent=2))
    (output.parent / "backtest-evidence.json").write_text(json.dumps(backtest_evidence, indent=2))
    (output.parent / "feature-matrix.json").write_text(json.dumps(feature_matrix, indent=2))


def update_forecast_log(snapshot, prices, path):
    """Freeze each issued forecast and score it once a later bar is available."""
    records = json.loads(path.read_text()) if path.exists() else []
    keys = {(r["ticker"], r["base_date"], r.get("prediction_kind", "unchanged_close_baseline"),
             round(r["predicted_next_close"], 6))
            for r in records}
    for asset in snapshot["assets"]:
        if asset["status"] in ("awaiting_latest_price_bar", "stale_price_bar"):
            continue
        if any(p["ticker"] == asset["ticker"] and p["date"] > asset["price_as_of"] for p in prices):
            continue
        kind = (("validated_ridge_panel" if asset.get("status") == "validated_panel" else
                 "validated_ridge_ticker") if "forecast" in asset else "unchanged_close_baseline")
        predicted = asset.get("forecast", asset["baseline_next_close"])
        key = (asset["ticker"], asset["price_as_of"], kind, round(predicted, 6))
        if key not in keys:
            records.append({"ticker": key[0], "exchange": asset["exchange"], "base_date": key[1],
                            "predicted_next_close": predicted,
                            "prediction_kind": kind,
                            "base_close": asset["current_price"],
                            "issued_utc": snapshot["generated_utc"]})
            keys.add(key)
    for record in records:
        if "actual_next_close" in record:
            continue
        later = sorted((p for p in prices if p["ticker"] == record["ticker"] and
                        p["date"] > record["base_date"]), key=lambda p: p["date"])
        if later:
            record["actual_date"] = later[0]["date"]
            record["actual_next_close"] = later[0]["close"]
            record["absolute_error"] = abs(record["predicted_next_close"] - later[0]["close"])
            record["baseline_absolute_error"] = abs(record["base_close"] - later[0]["close"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "fetch", "report", "run", "score"])
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "report.html")
    args = parser.parse_args(argv)
    load_local_keys()
    config = json.loads(args.config.read_text())
    validate_config(config, require_live=args.command in ("fetch", "run"))
    if args.command == "check":
        print(json.dumps(setup_status(config), indent=2))
        return
    if args.command == "score":
        log_path = args.data / "forecast_log.json"
        if not log_path.exists():
            raise FileNotFoundError(f"No issued forecasts in {log_path}")
        prices = merge_rows(args.data / "prices.json", fetch_prices(config), ("ticker", "date"))
        update_forecast_log({"assets": []}, prices, log_path)
        records = json.loads(log_path.read_text())
        scored = sum("actual_next_close" in r for r in records)
        print(f"Scored {scored}/{len(records)} issued forecasts; {len(records) - scored} await a later price bar")
        return
    if args.command in ("fetch", "run"):
        now = datetime.now(timezone.utc)
        social, audit = fetch_social(config, now, args.data / "apify_state.json")
        news = fetch_news(config, now)
        prices = fetch_prices(config)
        merge_rows(args.data / "social.json", social, ("exchange", "ticker", "source", "timestamp", "text"))
        merge_rows(args.data / "news.json", news, ("exchange", "ticker", "url"))
        merge_rows(args.data / "prices.json", prices, ("ticker", "date"))
        (args.data / "audit.json").write_text(json.dumps(audit, indent=2))
        print(f"Fetched {len(social)} social posts, {len(news)} news articles, {len(prices)} price bars")
    if args.command in ("report", "run"):
        loaded = [json.loads((args.data / f"{name}.json").read_text()) for name in ("prices", "social", "news", "audit")]
        make_report(config, *loaded, args.output, args.data / "forecast_log.json")
        update_forecast_log(json.loads((args.output.parent / "snapshot.json").read_text()), loaded[0],
                            args.data / "forecast_log.json")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, requests.RequestException, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
