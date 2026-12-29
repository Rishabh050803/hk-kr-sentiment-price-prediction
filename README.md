# HK/KR sentiment to next-session price research

Python pipeline for five Hong Kong and five South Korean equities. It calls two Apify social Actors or Actor tasks per exchange, Exa for recent news, and Yahoo Finance's daily chart endpoint for price bars. It saves normalized records, creates a ranked HTML report, and forecasts the next completed session's close only when it has enough historical sentiment observations for a walk-forward check.

## Setup

Requires Python 3.11+ and network access to Apify, Exa, and Yahoo Finance.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp config.example.json config.json
cp .env.example .env
chmod 600 .env
```

The example config names public LIHKG and Naver Finance Actors and one public Telegram channel per exchange. The Hong Kong channel is `StockIntelligence`; the Korean channel is `moneythemestock`. Telegram is an allowed second source in the assignment. Both channels publish market commentary and linked news, so channel sentiment should be interpreted as publisher/channel tone rather than a representative retail-investor sample. You can replace either with Futu/Moomoo or Daum Finance if you have a compatible Actor. For a public Actor, set `actor_id`; for an Actor task, set `task_id`. Template variables are `{query}`, `{ticker}`, `{ticker_code}`, `{name}`, `{local_name}`, `{since}` (`YYYY-MM-DD`), `{since_us}` (`MM/DD/YY`), and `{until}`. The shared Telegram scrape is cached within a run, so the default uses 12 Apify runs: five LIHKG searches, five Naver board scrapes, and two Telegram channel scrapes. The `match_text` setting matches Telegram posts to explicit asset names or ticker codes. Confirm Actor cost and terms before running.

Put `APIFY_TOKEN` and `EXA_API_KEY` in the local `.env` file beside `pipeline.py`, or set them in your environment. Existing environment variables take precedence over `.env`. Keep keys out of Git, reports, and logs. The generated `data/` directory, `.env`, and `config.json` are local; the `.example` files are safe to commit.

```bash
python pipeline.py run --config config.json
```

Before any paid calls, use `python pipeline.py check --config config.json`. It reports only whether keys and social sources are configured; it never prints key values. A `run` or `fetch` also checks the full configuration before its first provider request.

Open `report.html` and inspect `snapshot.json`, `backtest-evidence.json`, and `feature-matrix.json`. The evidence contains each chronological test prediction, its actual outcome, the unchanged-close baseline, training size, and latest training target date. The matrix contains the aggregate model inputs, daily closes, and mention counts, without post text or provider credentials. `data/audit.json` lists the Actor IDs, run IDs, raw row counts, accepted row counts, and cap warnings. `data/forecast_log.json` freezes issued baseline and model forecasts and fills in actual next-session closes and errors after a later run. After the next market close, `python pipeline.py score` refreshes price bars and scores issued forecasts without calling Apify or Exa; then `python pipeline.py report` updates the scorecard. `python pipeline.py fetch` ingests all sources; `python pipeline.py report` rebuilds the report from saved data. Apify jobs start asynchronously; `data/apify_state.json` records each run ID immediately so a repeated command resumes that run instead of paying to start it again. Repeated fetches merge records by identity.

For historical training data, backfill Telegram and Exa in dated windows. Set a spending ceiling that fits your Apify account; the command checks usage before each Actor run and resumes completed windows:

```bash
python backfill.py --from-date 2026-09-19 --to-date 2026-12-17 \
  --window-days 15 --max-posts-per-channel 700 --max-apify-usage-usd 4.5
python pipeline.py report
```

The backfill does not fabricate Naver or LIHKG history. Their dated searches remain uneven or capped, and Telegram channel content is often publisher summaries rather than retail-investor discussion. Exa's estimated publication dates and source archives also limit historical completeness. The report exposes each source's observed date range and cap warnings.

## Live sample, 29 December 2026

[View the live HTML report](examples/live-report.html), [machine-readable snapshot](examples/live-snapshot.json), [aggregate feature matrix](examples/feature-matrix.json), [fold-level backtest evidence](examples/backtest-evidence.json), and [forecast log](examples/live-forecast-log.json). The local historical dataset contains 1,785 asset-tagged social records and 618 dated Exa results; the report ranks assets using only the recent 10-day window. Two social sources contributed to every ticker. Historical backfill enabled 502 walk-forward tests across seven individual ticker models and two exchange panels; the panels supply forecasts for the three tickers with shorter individual histories. Each table compares model error with the unchanged-close baseline and states when the model was worse. All ten December 28 unchanged-close baselines have been scored against December 29 closes. The five Hong Kong intraday model forecasts and their five revisions are also scored; the earliest model version averaged 1.31% absolute percentage error and the revision averaged 1.15%, compared with 0.70% for the earlier baseline. Model forecasts issued after the December 29 close await December 30 outcomes. One Hong Kong ticker has no post in the latest price-bar interval, so its next-session prediction falls back to the unchanged-close baseline while its historical validation remains visible. The public sample contains aggregate results, not API credentials or raw social text.

![Live report preview](examples/live-report.png)

## Required Actor output

Each post needs a timestamp with UTC offset (`timestamp`, `createdAt`, `created_at`, `writtenAt`, `date`, `publishedAt`, or `publishedDate`) and text (`own_text`, `text`, `content`, `body`, `message`, or `title`). Optional fields: `likes`/`likeCount`/`like_count`, `reposts`/`shares`/`retweets`, `views`/`viewCount`, `followers`/`followerCount`, `url`/`link`/`postUrl`/`thread_url`. Nested `author.followers` and `engagement.likes/shares/views` are also handled. Telegram channel subscriber counts are stored separately as `channel_subscribers`; they are not author follower counts. Missing engagement becomes zero, while unavailable follower and subscriber counts remain null. Missing timestamps and text are rejected and counted in the audit. UTC timestamps are aligned to the preceding exchange close and next exchange close. Each provider's query syntax must be checked against its Actor schema. The configurable `{query}` joins ticker, cashtag, name, and keyword aliases with `OR`; the preconfigured Naver Actor uses the stock code, and LIHKG uses stock code and local company name as separate keywords.

The live report includes aggregate engagement-field counts. In the collected sample, the connected Actors exposed views and some likes, but no author follower counts or positive repost counts. The model excludes these fields, so their absence does not change its backtest calculation.

## Modeling and validation

The target is next trading session close / current close − 1. Model features are social mention count and mean word-list sentiment, Exa news count and sentiment, previous return, three-session momentum, and five-session return volatility. Engagement, source counts, views, followers, and channel subscribers are retained for audit and reporting but excluded from the model. Historical likes and reactions were measured at scrape time, after publication, so using them in the backtest would leak later information. Sentiment uses a compact English/Chinese/Korean lexicon and is an interpretable baseline, not a multilingual language model.

The model is ridge regression on features standardized **inside each training fold**. A ticker model needs 30 social-observed labeled sessions for training and at least eight later one-step tests. When a ticker lacks that history, an exchange panel can be used after at least 50 training observations across 20 dates, followed by at least 20 tests across eight later dates. A panel forecast transfers information from other tickers, so the report also shows each ticker's own test count. Every test trains only on outcomes known at its cutoff; the report compares ticker price MAE or panel return MAE with the unchanged-close baseline. Backtests condition on days with observed social posts and may not generalize to quiet days. A final model fits all available labels and predicts from the last completed bar. A forecast is suppressed when the latest bar is missing after market close, stale, or has no current social posts, or when one of the two configured social sources has no recent posts. A backtested model may still underperform the baseline, and the report labels that outcome explicitly. `forecast_log.json` keeps earlier baseline forecasts and separately freezes later model forecasts or revisions before scoring them. It never adds a forecast after a later price bar is already available.

The scorecard shows whether each issued prediction preceded the target session or was made during that session before its close. Revisions are retained separately, and the cohort table compares the first and latest model versions while counting each ticker once per version. This distinction matters for the December 29 Hong Kong model forecasts, which were issued during the target session; the December 28 unchanged-close reference forecasts preceded it.

Current price in the report means the latest completed daily close, not a live quote. Support and resistance are the minimum low and maximum high of the latest 20 available sessions. Position is shown as none because this research pipeline does not manage an account or create trade orders. This is a research exercise, not investment advice.

## Reproduction and submission

Run `python -m unittest discover -s tests -v` before sharing. Run `python replay_backtest.py` to recompute the public backtest and current forecasts from `examples/feature-matrix.json`, then check them against the evidence and snapshot. This offline check needs no provider keys or network access. Repository: [hk-kr-sentiment-price-prediction](https://github.com/Rishabh050803/hk-kr-sentiment-price-prediction). Provide the **Actor and task IDs** used. A reviewer can reproduce fresh ingestion with their own `APIFY_TOKEN` and `EXA_API_KEY`; provider credentials should be shared deliberately and kept out of Git. The live sample is included.

API references: [Apify Actor run endpoint](https://docs.apify.com/api/v2/actors-run-post), [LIHKG Actor](https://apify.com/claude_code_reviewer/lihkg-scraper-en), [Naver discussion Actor](https://apify.com/hgservices/naver-stock-discussion-scraper), [Telegram Actor](https://apify.com/rsiddiq95/telegram-channel-scraper), [Exa Search quickstart](https://exa.ai/docs/search/quickstart).
