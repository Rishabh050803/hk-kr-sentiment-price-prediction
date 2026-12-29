"""Backfill dated Telegram and Exa records in bounded, resumable windows."""
import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path

from pipeline import (ROOT, actor_dataset, iso_dt, load_local_keys, matches_asset,
                      merge_rows, normalize_social, number, request_json, sentiment, validate_config)


def windows(first, last, days):
    current = first
    while current <= last:
        end = min(last, current + timedelta(days=days - 1))
        yield current, end
        current = end + timedelta(days=1)


def apify_budget_ok(token, max_usage_usd, max_posts):
    response = request_json("GET", "https://api.apify.com/v2/users/me/limits",
                            headers={"Authorization": f"Bearer {token}"})["data"]
    current = response["current"]["monthlyUsageUsd"]
    account_limit = response["limits"]["maxMonthlyUsageUsd"]
    estimate = .40 * max_posts / 1000 + .15
    if current + estimate > min(max_usage_usd, account_limit):
        raise RuntimeError(f"Apify backfill stopped near usage cap: ${current:.2f} used")
    return current


def backfill_social(config, data_dir, first_date, last_date, max_posts, max_usage_usd):
    token = os.environ.get("APIFY_TOKEN")
    if not token:
        raise RuntimeError("APIFY_TOKEN is required for social backfill")
    audit_path = data_dir / "audit.json"
    social_path = data_dir / "social.json"
    for exchange, ec in config["exchanges"].items():
        actor = ec["sources"].get("Telegram")
        if not actor or not actor.get("actor_id"):
            raise RuntimeError(f"{exchange} needs a Telegram Actor for this backfill")
        for start, end in windows(first_date, last_date, config["backfill_window_days"]):
            label = f"{start}/{end}"
            audit = json.loads(audit_path.read_text()) if audit_path.exists() else []
            if any(r.get("backfill_window") == label and r.get("exchange") == exchange for r in audit):
                continue
            current = apify_budget_ok(token, max_usage_usd, max_posts)
            actor_input = {"channels": actor["input"]["channels"], "maxPostsPerChannel": max_posts,
                           "dateFrom": start.isoformat(), "dateTo": end.isoformat()}
            identifier = actor["actor_id"]
            data, run_id, reused = actor_dataset("actors", identifier.replace("/", "~"), actor_input,
                                                 token, data_dir / "apify_state.json")
            subscribers = next((number(r.get("subscribers")) for r in data if isinstance(r, dict)
                                and r.get("kind") == "channel_meta"), 0)
            incoming, audit_rows = [], []
            for asset in ec["assets"]:
                good = []
                for raw in data:
                    if not isinstance(raw, dict):
                        continue
                    body = " ".join(str(raw.get(k) or "") for k in
                                    ("title", "own_text", "text", "content", "body", "message"))
                    if not matches_asset(body, asset):
                        continue
                    post = normalize_social({**raw, "subscribers": subscribers} if subscribers else raw,
                                            exchange, "Telegram", asset["ticker"])
                    if post and start <= iso_dt(post["timestamp"]).date() <= end:
                        good.append(post)
                incoming.extend(good)
                audit_rows.append({"exchange": exchange, "ticker": asset["ticker"], "source": "Telegram",
                                   "raw": len(data), "accepted": len(good), "actor_or_task_id": identifier,
                                   "actor_run_reused": reused, "run_id": run_id, "backfill_window": label,
                                   "cap": max_posts})
            merge_rows(social_path, incoming, ("exchange", "ticker", "source", "timestamp", "text"))
            audit.extend(audit_rows)
            audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2))
            print(f"{exchange} {label}: {len(data)} raw, {len(incoming)} asset-tagged "
                  f"(Apify usage before: ${current:.2f}; run {run_id})", flush=True)


def backfill_news(config, data_dir, first_date, last_date):
    key = os.environ.get("EXA_API_KEY")
    if not key:
        raise RuntimeError("EXA_API_KEY is required for news backfill")
    state_path = data_dir / "exa_backfill_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    for start, end in windows(first_date, last_date, config["backfill_window_days"]):
        for exchange, ec in config["exchanges"].items():
            for asset in ec["assets"]:
                ticker = asset["ticker"]
                state_key = f"{ticker}:{start}/{end}"
                if state_key in state:
                    continue
                result = request_json("POST", "https://api.exa.ai/search",
                                      headers={"Authorization": f"Bearer {key}"},
                                      json={"query": f"{asset['name']} {ticker} stock company earnings market news",
                                            "numResults": config["news_results_per_asset"],
                                            "startPublishedDate": f"{start}T00:00:00.000Z",
                                            "endPublishedDate": f"{end + timedelta(days=1)}T00:00:00.000Z",
                                            "contents": {"highlights": {"maxCharacters": 500}}})
                rows = []
                for item in result.get("results", []):
                    stamp = iso_dt(item.get("publishedDate"))
                    if not stamp or not start <= stamp.date() <= end:
                        continue
                    body = " ".join([str(item.get("title") or ""),
                                     " ".join(item.get("highlights") or [])]).strip()
                    if body:
                        rows.append({"timestamp": stamp.isoformat(), "exchange": exchange,
                                     "source": "Exa", "ticker": ticker, "text": body,
                                     "url": item.get("url") or "", "sentiment": sentiment(body)})
                merge_rows(data_dir / "news.json", rows, ("exchange", "ticker", "url"))
                state[state_key] = {"accepted": len(rows)}
                state_path.write_text(json.dumps(state, indent=2))
                print(f"Exa {exchange} {ticker} {start}/{end}: {len(rows)} dated results", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--from-date", type=date.fromisoformat, required=True)
    parser.add_argument("--to-date", type=date.fromisoformat, required=True)
    parser.add_argument("--window-days", type=int, default=15)
    parser.add_argument("--max-posts-per-channel", type=int, default=700)
    parser.add_argument("--max-apify-usage-usd", type=float, required=True)
    parser.add_argument("--skip-social", action="store_true")
    parser.add_argument("--skip-news", action="store_true")
    args = parser.parse_args(argv)
    if args.from_date > args.to_date or args.window_days < 1 or args.max_posts_per_channel < 1:
        parser.error("invalid backfill date range or window/post limit")
    if args.skip_social and args.skip_news:
        parser.error("both sources cannot be skipped")
    load_local_keys()
    config = json.loads(args.config.read_text())
    validate_config(config)
    config["backfill_window_days"] = args.window_days
    args.data.mkdir(parents=True, exist_ok=True)
    if not args.skip_social:
        backfill_social(config, args.data, args.from_date, args.to_date,
                        args.max_posts_per_channel, args.max_apify_usage_usd)
    if not args.skip_news:
        backfill_news(config, args.data, args.from_date, args.to_date)


if __name__ == "__main__":
    main()
