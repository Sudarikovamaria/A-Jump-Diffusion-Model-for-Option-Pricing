# Volatility clustering data

Keep the source files in `data/raw/` and the generated tables in `data/processed/`. Both directories are local to your checkout and ignored by Git.

## Download the source files

1. **HistData SPX/USD M1, 2018–2025.** Choose **Generic ASCII → M1 (1 Minute Bar) Data → SPX/USD** and download one ZIP per year from 2018 through 2025. Save them in `data/raw/` as `histdata_spxusd_m1_<year>.zip`, for example `histdata_spxusd_m1_2018.zip`. Keep the original ZIP contents. The script reads `DAT_ASCII_SPXUSD_M1_<year>.csv` directly from each archive. The headerless CSVs contain the timestamp, bid open, high, low, close and a volume field that is zero in these files. Each ZIP also includes HistData's gap report. The eight source files used in this project contain 2,593,229 one-minute bars. [HistData downloads](https://www.histdata.com/download-free-forex-historical-data/) · [File specification](https://www.histdata.com/f-a-q/data-files-detailed-specification/)
2. **FRED SP500, 2018–2025.** Download daily data for 2018-01-01 through 2025-12-31. Save the CSV in `data/raw/fred_sp500_daily_2018_2025.csv`. The expected columns are `observation_date` and `SP500`. The source file used in this project contains 2,011 published index closes. The script uses this series to check session alignment, coverage and price discrepancies. [FRED series and usage terms](https://fred.stlouisfed.org/series/SP500) · [CSV for the study period](https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2018-01-01&coed=2025-12-31)

## Run the preprocessing

From the repository root, enter the `volatility clustering effect` directory. Run these commands in a Python 3.13 environment. The versions below were used to reproduce the prepared tables. [Processing script](../volatility_clustering/data.py)

```sh
cd "volatility clustering effect"
python3 -m pip install "exchange-calendars==4.13.4" "pandas==3.1.2" "numpy==2.5.5"
python3 volatility_clustering/data.py
```

The script uses `data/raw/` by default and creates both tables in `data/processed/`. A repeat run refreshes those tables. Use `--raw-dir` or `--processed-dir` to choose another location.

To also generate a local CSV with coverage, exclusion counts and agreement between the closing returns, run the script with the quality report option.

```sh
python3 volatility_clustering/data.py --quality-report data/processed/data_quality.csv
```

## Processing performed

1. Parsed timestamps and validated positive, finite OHLC prices and the order of the high and low relative to the open and close. Dropped exact duplicate OHLC rows after assigning UTC timestamps. A timestamp with conflicting quotes would be treated as missing.
2. Applied New York local time before 2018-12-16. From that date, added six hours to the raw stamp, interpreted the result as Zurich local time and converted it to UTC. The regime dates follow the independently documented timing of SPX/USD. Used the XNYS calendar, including exchange holidays and early closings. [Timestamp evidence](https://pypi.org/project/tradedesk-marketdata/2.0.0/) · [NYSE market hours](https://www.nyse.com/markets/hours-calendars)
3. Built a five-minute grid for each session. The first boundary uses the first minute's open. Subsequent boundaries use the close of the minute immediately before each boundary. Calculated each return as the log ratio of two adjacent boundary prices in the same session. Retained all calendar slots and left returns blank when a required boundary price was missing.
4. Calculated daily realized variance as the sum of squared five-minute returns and bipower variation as `π/2` times the sum of products of adjacent absolute returns. Each daily value requires the complete sequence for its actual session length.
5. Joined HistData and FRED on the NYSE session date. Calculated close-to-close log returns only across consecutive calendar sessions with both prices available within each series. The paired comparison flag requires valid returns from both sources. A third-party HistData implementation reports an instrument issue for June 17–19, 2020. Those sessions are flagged for review. Their closes differ from FRED by less than 0.04%, so this daily check leaves the intraday issue unverified and the sessions remain in the prepared sample. [Published HistData instrument exception](https://pypi.org/project/tradedesk-marketdata/2.0.0/#the-symbol-map-symbol-map)
6. Applied the same coverage rule across years. A regular session is a candidate for the primary comparison if it has at least 380 of 390 usable minute bars and all 78 five-minute returns. The current split reserves 2019–2021 for training, 2022 for validation and 2024–2025 for testing. The 2018 rows support a timestamp check and the 2023 rows support a coverage review.

## Processed files

| File | Contents |
|---|---|
| `processed/histdata_5min.csv.gz` | One row per expected five-minute interval. Includes the session date, end time in UTC, one-based slot, start and end prices, observed source minutes in the interval, and log return |
| `processed/daily_sessions.csv` | One row per NYSE session. Includes session hours, expected and observed minute and five-minute counts, variance measures, closes and daily returns, and the sample and source-quality flags |

Use `session_date` to join the two files. `coverage_pass` marks regular sessions with at least 380 minutes. `complete_regular_session` also requires all 78 five-minute returns. `primary_sample_candidate` combines these checks with the proposed split. `close_comparison_valid` marks rows suitable for paired HistData–FRED return comparisons. `source_review` identifies the three dates with an external warning.

## Preparation checks

The preparation removed 415 exact duplicate quote rows. It produced 156,210 expected five-minute intervals across 2,011 sessions, with 150,379 valid returns. Under the primary coverage rule, the proposed split contains 627 training, 246 validation and 483 test sessions. In 2023, 139 of 248 regular sessions had at least 380 one-minute bars. By the same rule, 491 of 496 regular sessions passed in 2024–2025.

The training-only intraday scale and jump classifications are calculated when fitting and evaluating the models.
