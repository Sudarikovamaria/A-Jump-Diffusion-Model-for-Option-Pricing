from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from exchange_calendars import get_calendar

from config import INTERVAL_MINUTES, MARKET_SOURCES, PROCESSED_DIR, PROJECT_DIR, SESSION_SLOTS

PRICE_COLUMNS = ["open", "high", "low", "close"]
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
TRAIN_END = "2024-12-31"
VALIDATION_END = "2025-12-31"
MINIMUM_MINUTE_BARS = 380


def _read_syncster(path: Path) -> pd.DataFrame:
    import duckdb

    with duckdb.connect() as connection:
        bars = connection.execute("SELECT ts, open, high, low, close FROM read_parquet(?)", [str(path)]).df()
    return bars.assign(time=pd.to_datetime(bars.pop("ts"), utc=True))


def _read_yahoo(path: Path) -> pd.DataFrame:
    with ZipFile(path) as archive:
        members = sorted(name for name in archive.namelist() if Path(name).parent.name == "spx-5m" and name.endswith(".csv"))
        daily = []
        for name in members:
            with archive.open(name) as file:
                bars = pd.read_csv(file, usecols=["time", *PRICE_COLUMNS])
            stamps = pd.to_datetime(Path(name).stem + " " + bars["time"], format="%Y-%m-%d %H:%M")
            daily.append(bars.assign(time=stamps.dt.tz_localize("America/New_York").dt.tz_convert("UTC")))
    return pd.concat(daily, ignore_index=True)


def _clean_bars(bars: pd.DataFrame, frequency: int) -> pd.DataFrame:
    prices = bars[PRICE_COLUMNS]
    valid_prices = np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
    ordered = bars["low"].le(prices[["open", "close"]].min(axis=1)) & bars["high"].ge(prices[["open", "close"]].max(axis=1))
    valid_time = bars["time"].eq(bars["time"].dt.floor(f"{frequency}min"))
    clean = bars.loc[valid_prices & ordered & valid_time].drop_duplicates()
    return clean.loc[~clean["time"].duplicated(keep=False)].set_index("time").sort_index()


def _prepare_session(bars: pd.DataFrame, date: pd.Timestamp, opens: pd.Timestamp, closes: pd.Timestamp, frequency: int):
    spacing = pd.Timedelta(minutes=frequency)
    starts = pd.date_range(opens, closes, freq=spacing, inclusive="left").as_unit(bars.index.unit)
    grid = bars.loc[opens:starts[-1]].reindex(starts)
    bars_per_interval = INTERVAL_MINUTES // frequency
    closing_prices = grid["close"].to_numpy()[bars_per_interval - 1::bars_per_interval]
    boundary_prices = np.r_[grid["open"].iat[0], closing_prices]
    returns = np.diff(np.log(boundary_prices))
    source_counts = grid["close"].notna().to_numpy().reshape(-1, bars_per_interval).sum(axis=1)
    interval_ends = starts[bars_per_interval - 1::bars_per_interval] + spacing
    is_complete = np.isfinite(returns).all()
    intraday = pd.DataFrame({
        "session_date": date.strftime("%Y-%m-%d"),
        "interval_end_utc": interval_ends.strftime(UTC_FORMAT),
        "slot": np.arange(1, len(returns) + 1),
        "start_price": boundary_prices[:-1],
        "end_price": boundary_prices[1:],
        "source_bars": source_counts,
        "log_return": returns,
    })
    daily = {
        "session_date": date,
        "open_utc": opens.strftime(UTC_FORMAT),
        "close_utc": closes.strftime(UTC_FORMAT),
        "expected_source_bars": len(starts),
        "observed_source_bars": int(source_counts.sum()),
        "expected_5min_returns": len(returns),
        "observed_5min_returns": int(np.isfinite(returns).sum()),
        "session_close": closing_prices[-1],
        "realized_variance": np.square(returns).sum() if is_complete else np.nan,
        "bipower_variation": (np.pi / 2) * np.abs(returns[1:] * returns[:-1]).sum() if is_complete else np.nan,
    }
    return intraday, daily


def _prepare_market(bars: pd.DataFrame, frequency: int, role: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    local_dates = bars.index.tz_convert("America/New_York")
    start, end = local_dates[0].date().isoformat(), local_dates[-1].date().isoformat()
    schedule = get_calendar("XNYS", start=start, end=end).schedule
    sessions, statistics = [], []
    for date, opens, closes in schedule[["open", "close"]].itertuples(name=None):
        intraday, daily = _prepare_session(bars, date, opens, closes, frequency)
        sessions.append(intraday)
        statistics.append(daily)
    daily = pd.DataFrame(statistics).set_index("session_date")
    dates = daily.index
    if role == "primary":
        daily["split"] = np.select([dates <= TRAIN_END, dates <= VALIDATION_END], ["train", "validation"], default="test")
    else:
        daily["split"] = "test"
    regular = daily["expected_5min_returns"].eq(SESSION_SLOTS)
    enough_bars = daily["observed_source_bars"].ge(MINIMUM_MINUTE_BARS) if frequency == 1 else pd.Series(True, index=dates)
    complete = daily["observed_5min_returns"].eq(SESSION_SLOTS)
    daily["exclusion_reason"] = np.select(
        [~regular, ~enough_bars, ~complete],
        ["short_session", "insufficient_minute_coverage", "missing_5min_returns"],
        default="",
    )
    daily["complete_regular_session"] = daily["exclusion_reason"].eq("")
    return pd.concat(sessions, ignore_index=True), daily


def summarize_data_quality(source: str, daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, sessions in daily.groupby("split", sort=False):
        rows.append({
            "source": source, "split": split, "start": sessions.index[0].date(), "end": sessions.index[-1].date(),
            "scheduled_sessions": len(sessions), "complete_regular_sessions": int(sessions["complete_regular_session"].sum()),
            "expected_source_bars": sessions["expected_source_bars"].sum(), "observed_source_bars": sessions["observed_source_bars"].sum(),
            "expected_5min_returns": sessions["expected_5min_returns"].sum(), "observed_5min_returns": sessions["observed_5min_returns"].sum(),
            "short_sessions": sessions["exclusion_reason"].eq("short_session").sum(),
            "insufficient_minute_coverage": sessions["exclusion_reason"].eq("insufficient_minute_coverage").sum(),
            "missing_5min_returns": sessions["exclusion_reason"].eq("missing_5min_returns").sum(),
        })
    return pd.DataFrame(rows)


def prepare_data(raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    inputs = {
        "spx500usd": (_read_syncster, "spx500usd_1min.parquet", 1, "primary"),
        "spx": (_read_yahoo, "spx_yahoo_5min.zip", INTERVAL_MINUTES, "cross_source"),
    }
    reports = []
    processed_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed_dir) as folder:
        temporary = Path(folder)
        for source in MARKET_SOURCES:
            read, name, frequency, role = inputs[source]
            bars = _clean_bars(read(raw_dir / name), frequency)
            intraday, daily = _prepare_market(bars, frequency, role)
            intraday.to_csv(temporary / f"{source}_5min.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
            daily.to_csv(temporary / f"{source}_sessions.csv", date_format="%Y-%m-%d")
            reports.append(summarize_data_quality(source, daily))
        for file in temporary.iterdir():
            file.replace(processed_dir / file.name)
    return pd.concat(reports, ignore_index=True)


def main() -> None:
    parser = ArgumentParser(description="Prepare SPX500USD and SPX five-minute returns on the NYSE session calendar.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_DIR / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--quality-report", type=Path, help="Optional path for the data quality CSV.")
    args = parser.parse_args()
    report = prepare_data(args.raw_dir, args.processed_dir)
    if args.quality_report is not None:
        args.quality_report.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(args.quality_report, index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
