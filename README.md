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

Put `APIFY_TOKEN` and `EXA_API_KEY` in the local `.env` file beside `pipeline.py`, or set them in your environment. Existing environment variables take precedence over `.env`. Keep keys out of Git, reports, logs, and email. The generated `data/` directory, `.env`, and `config.json` are local; the `.example` files are safe to commit.

```bash
python pipeline.py run --config config.json
```

Before any paid calls, use `python pipeline.py check --config config.json`. It reports only whether keys and social sources are configured; it never prints key values. A `run` or `fetch` also checks the full configuration before its first provider request.

Open `report.html` and inspect `snapshot.json`. `data/audit.json` lists the Actor IDs, run IDs, raw row counts, and accepted row counts. `data/forecast_log.json` freezes issued forecasts and fills in the actual next-session close and errors after a later run. After the next market close, `python pipeline.py score` refreshes price bars and scores issued forecasts without calling Apify or Exa. `python pipeline.py fetch` ingests all sources; `python pipeline.py report` rebuilds the report from saved data. Apify jobs start asynchronously; `data/apify_state.json` records each run ID immediately so a repeated command resumes that run instead of paying to start it again. Repeated fetches merge records by identity. For an initial historical backfill, raise `lookback_days` in the private config only if all selected Actors can retrieve that period, then return to 10 days for incremental runs. Exa's result limits and source archives may prevent a complete historical backfill.

## Live sample, 28 December 2026

[View the live HTML report](examples/live-report.html) and [machine-readable snapshot](examples/live-snapshot.json). This run used 624 asset-tagged social records, 75 recent Exa results, and 1,255 daily price bars. Two social sources contributed to every ticker. Only 90 of the 624 posts had nonzero word-list sentiment; the report shows this coverage by ticker. The 10-day setting is a collection cutoff, not complete 10-day coverage: every Naver board reached the configured 100-post cap, and four boards contain only Dec 28 posts. The report's source coverage table shows the first and last accepted post dates and cap warnings. The available social history had only zero to four labeled sessions per ticker, so no sentiment-model forecast passed the 38-session validation gate. The report shows an unchanged-close reference prediction and its last-20-session baseline MAE for each asset. The reference predictions are frozen in [the forecast log](examples/live-forecast-log.json); realized next-session errors remain pending until the next market bar. The public sample contains aggregate results, not API credentials or raw social text.

![Live report preview](examples/live-report.png)

## Required Actor output

Each post needs a timestamp with UTC offset (`timestamp`, `createdAt`, `created_at`, `writtenAt`, `date`, `publishedAt`, or `publishedDate`) and text (`own_text`, `text`, `content`, `body`, `message`, or `title`). Optional fields: `likes`/`likeCount`/`like_count`, `reposts`/`shares`/`retweets`, `views`/`viewCount`, `followers`/`followerCount`, `url`/`link`/`postUrl`/`thread_url`. Nested `author.followers` and `engagement.likes/shares/views` are also handled. Telegram channel subscriber counts are stored separately as `channel_subscribers`; they are not author follower counts. Missing engagement becomes zero, while unavailable follower and subscriber counts remain null. Missing timestamps and text are rejected and counted in the audit. UTC timestamps are aligned to the preceding exchange close and next exchange close. Each provider's query syntax must be checked against its Actor schema. The configurable `{query}` joins ticker, cashtag, name, and keyword aliases with `OR`; the preconfigured Naver Actor uses the stock code, and LIHKG uses stock code and local company name as separate keywords.

## Modeling and validation

The target is next trading session close / current close − 1. Daily features include social mention count, mean unweighted and engagement-weighted word-list sentiment, Exa news count and sentiment, previous return, three-session momentum, five-session return volatility, and per-source mention counts. Engagement weighting uses reported likes and reposts; views and followers are preserved for audit but are not model features. Sentiment uses a compact English/Korean lexicon and is an interpretable baseline, not a multilingual language model.

The model is ridge regression on features standardized **inside each training fold**. After at least 30 social-observed labeled sessions, expanding-window one-step tests evaluate at least eight later sessions. Every test prediction trains only on labels already available at that cutoff. The report shows model price MAE and the unchanged-close baseline MAE. A final model fits all available labels and predicts from the last completed bar. No sentiment-model forecast appears if either configured social source has no recent posts, the latest bar is stale, the current feature day has no social posts, or fewer than 38 social-observed labeled sessions exist. A 10-day collection alone is therefore expected to show `insufficient_sentiment_history`. The report still provides the unchanged-close baseline as a clearly labeled n+1 reference prediction, and `forecast_log.json` records it for checking when the next bar arrives. The code will not present an untested sentiment-model number as validated.

Current price in the report means the latest completed daily close, not a live quote. Support and resistance are the minimum low and maximum high of the latest 20 available sessions. Position is shown as none because this research pipeline does not manage an account or create trade orders. This is a research exercise, not investment advice.

## Reproduction and submission

Run `python -m unittest discover -s tests -v` before sharing. Repository: [hk-kr-sentiment-price-prediction](https://github.com/Rishabh050803/hk-kr-sentiment-price-prediction). Provide the **Actor and task IDs** used. A reviewer can reproduce the pipeline with their own `APIFY_TOKEN` and `EXA_API_KEY`. Do not email API tokens: they grant account access and should be shared only through a secure secret channel if truly required. The live sample is included.

API references: [Apify Actor run endpoint](https://docs.apify.com/api/v2/actors-run-post), [LIHKG Actor](https://apify.com/claude_code_reviewer/lihkg-scraper-en), [Naver discussion Actor](https://apify.com/hgservices/naver-stock-discussion-scraper), [Telegram Actor](https://apify.com/rsiddiq95/telegram-channel-scraper), [Exa Search quickstart](https://exa.ai/docs/search/quickstart).
