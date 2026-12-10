# Market data for the volatility clustering experiment

The source archives and prepared tables are stored locally. Use the pinned source downloads to reproduce the data preparation.

| Local source file | Contents | Source |
|---|---|---|
| `raw/spx500usd_1min.parquet` | Syncster SPX500USD one-minute OHLC bars in UTC, 14 February 2023 to 2 October 2026 | [Pinned Parquet file](https://huggingface.co/datasets/Garyliuwen/historical-market-data/blob/6c420de/data/indices/1m/SPX500USD.parquet) |
| `raw/spx_yahoo_5min.zip` | Yahoo Finance S&P 500 index (`^GSPC`) five-minute OHLC bars, 19 May to 9 December 2026. Preparation reads the `spx-5m/` CSV files. | [Pinned GitHub archive](https://codeload.github.com/Alexduanran/spx-0dte-archive/zip/8d042fb134211133cafc95f94e3129c3ca05fdf0) · [Source format](https://github.com/Alexduanran/spx-0dte-archive/blob/8d042fb134211133cafc95f94e3129c3ca05fdf0/README.md) |

Use the same Syncster series for training, validation and the primary test. The exact cash index from Yahoo Finance provides a check on sensitivity to the data source. The data sources are kept as separate series. Their 2026 test windows overlap.

## Prepare the data

Run from the `volatility clustering effect` directory.

```sh
python3 -m pip install -r requirements.txt
python3 -m volatility_clustering.data --quality-report results/data_quality.csv
```

Preparation validates positive finite OHLC prices and the order of highs and lows. It removes exact duplicates and treats conflicting timestamps as missing. It converts Yahoo Finance local session times to UTC, keeps the minute data in UTC and aligns both sources to the NYSE trading calendar, including daylight saving time and early closes. It uses the opening price and the closes of the required intervals to construct log returns. The separate closing print stamped 16:00 is outside the regular five-minute grid. The last regular bar runs from 15:55 to 16:00 Eastern.

A regular session must have all 78 five-minute returns. The minute source must also have at least 380 of the 390 one-minute observations. No forward filling or overnight returns are used. Short and incomplete sessions remain in the output with their exclusion reasons, so ACF lags refer to calendar trading sessions. Daily realized variance is the sum of squared intraday log returns. Bipower variation uses adjacent absolute intraday returns.

The `processed/` directory contains `spx500usd_5min.csv.gz`, `spx500usd_sessions.csv`, `spx_5min.csv.gz` and `spx_sessions.csv`. The two five-minute files contain interval ending times, prices, log returns and observed source-bar counts. The session tables record coverage, eligibility, the split, realized variance and bipower variation. Join tables for the same source by `session_date`.

## Verified sample

| Source | Period | Role | Complete regular sessions |
|---|---|---|---:|
| Syncster SPX500USD | 14 February 2023 to 31 December 2024 | Training | 468 |
| Syncster SPX500USD | 2 January to 31 December 2025 | Validation | 247 |
| Syncster SPX500USD | 2 January to 2 October 2026 | Primary test | 188 |
| Yahoo Finance SPX | 19 May to 9 December 2026 | Cross-source check | 140 |

[Data quality summary](../results/data_quality.csv)
