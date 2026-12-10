# Market data for the volatility clustering experiment

The experiment uses intraday S&P 500 price series to estimate daily price variation. Each five-minute return records movement within the trading session. Summing the squared returns measures variation across the whole session, including movements that reverse before the close.

## Data sources

| Save as | Coverage | Download |
|---|---|---|
| `data/raw/spx500usd_1min.parquet` | Syncster SPX500USD, one-minute bars from 14 February 2023 to 2 October 2026 | [Pinned Parquet download](https://huggingface.co/datasets/Garyliuwen/historical-market-data/resolve/6c420de/data/indices/1m/SPX500USD.parquet?download=true) · [File description](https://huggingface.co/datasets/Garyliuwen/historical-market-data/blob/main/data/indices/1m/SPX500USD.parquet) |
| `data/raw/spx_yahoo_5min.zip` | Yahoo Finance S&P 500 cash index (`^GSPC`), five-minute bars from 19 May to 9 December 2026 | [Pinned GitHub archive](https://codeload.github.com/Alexduanran/spx-0dte-archive/zip/8d042fb134211133cafc95f94e3129c3ca05fdf0) · [Archive format](https://github.com/Alexduanran/spx-0dte-archive#readme) |

- **Syncster SPX500USD** stores the symbol, bar start timestamp in UTC, open, high, low, close and a volume field. This is the main series because it covers separate periods for calibration, validation and testing. Using the same feed for all three stages keeps the price definition and data collection method consistent.
- **Yahoo Finance `^GSPC`** contains one CSV per date in the archive's `spx-5m/` directory, with bar start time in New York and open, high, low and close. It checks whether the result also holds for the cash index as quoted by a second feed. The test windows overlap, and evaluation uses the parameters fitted to Syncster.

Create `data/raw/` if needed and save each download with the name shown above. The preparation script reads the Yahoo ZIP directly. Both raw files and the generated data stay local to the checkout.

## Prepare the data

Run these commands from the `volatility clustering effect` directory. The pinned dependencies were tested with Python 3.13.

```sh
python3 -m pip install -r requirements.txt
python3 -m volatility_clustering.data --quality-report results/data_quality.csv
```

Preparation converts timestamps to UTC and aligns both series to the NYSE trading calendar. It checks positive finite OHLC prices, validates the high and low relative to the open and close, removes duplicate bars and treats conflicting timestamps as missing. Each return is the log price change between consecutive five-minute boundaries inside the session, starting at the session open. The last regular bar runs from 15:55 to 16:00 New York time.

A regular session runs from 09:30 to 16:00 New York time and contains 78 five-minute returns. The analysis requires all 78. For Syncster, at least 380 of the 390 one-minute bars must also be present. The script leaves gaps in the calendar and keeps a reason for each excluded session. Lag 1 therefore refers to consecutive trading sessions on the NYSE calendar.

| Output | Contents |
|---|---|
| `data/processed/spx500usd_5min.csv.gz` and `data/processed/spx_5min.csv.gz` | One row per expected five-minute interval. Each row has its session date, end time in UTC, interval number, start and end prices, source bar count and log return. |
| `data/processed/spx500usd_sessions.csv` and `data/processed/spx_sessions.csv` | One row per scheduled session. Each row records session hours, coverage, eligibility, the experiment split, realized variance (RV) and bipower variation (BPV). |
| `results/data_quality.csv` | Scheduled and usable session counts, available bars and reasons for exclusions by source and split. |

Join a source's session and five-minute tables by `session_date`. RV sums squared five-minute returns and is the primary measure for the historical comparison. BPV uses products of adjacent absolute returns and is less sensitive to isolated jumps. It contributes to calibration and the numerical validation of Heston–Kou, and serves as a secondary historical measure. [Barndorff-Nielsen and Shephard, 2004](https://academic.oup.com/jfec/article-abstract/2/1/1/960705)

## Data coverage and experiment split

| Source | Period | Role | Usable regular sessions |
|---|---|---|---:|
| Syncster SPX500USD | 14 February 2023 to 31 December 2024 | Fit the parameters and the intraday volatility profile | 468 |
| Syncster SPX500USD | 2 January to 31 December 2025 | Validate the simulation time step | 247 |
| Syncster SPX500USD | 2 January to 2 October 2026 | Evaluate the frozen models | 188 |
| Yahoo Finance SPX | 19 May to 9 December 2026 | Run the cross-source check with the same fitted parameters | 140 |

[Data quality summary](../results/data_quality.csv) · [Run the experiment](../README.md)
