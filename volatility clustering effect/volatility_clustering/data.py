from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from exchange_calendars import get_calendar

PROJECT_DIR = Path(__file__).resolve().parents[1]
HISTDATA_COLUMNS = ["stamp", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]
SPLIT_BY_YEAR = {
    2018: "timestamp_check",
    2019: "train",
    2020: "train",
    2021: "train",
    2022: "validation",
    2023: "coverage_review",
    2024: "test",
    2025: "test",
}
PRIMARY_SPLITS = ["train", "validation", "test"]
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
INTERVAL_MINUTES = 5
REGULAR_SESSION_MINUTES = 390
MINUTE_COVERAGE_THRESHOLD = 380
TIMESTAMP_CHANGE = pd.Timestamp("2018-12-16")
SOURCE_REVIEW_DATES = pd.date_range("2020-06-17", "2020-06-19")


def _read_histdata(raw_dir: Path, year: int) -> pd.DataFrame:
    with ZipFile(raw_dir / f"histdata_spxusd_m1_{year}.zip") as archive:
        with archive.open(f"DAT_ASCII_SPXUSD_M1_{year}.csv") as source:
            bars = pd.read_csv(source, sep=";", names=HISTDATA_COLUMNS, usecols=["stamp", *PRICE_COLUMNS])
    stamps = pd.to_datetime(bars.pop("stamp"), format="%Y%m%d %H%M%S", errors="coerce")
    bars = bars.apply(pd.to_numeric, errors="coerce")
    positive_prices = np.isfinite(bars).all(axis=1) & bars.gt(0).all(axis=1)
    ordered_prices = bars["low"].le(bars[["open", "close"]].min(axis=1)) & bars["high"].ge(bars[["open", "close"]].max(axis=1))
    valid = stamps.notna() & stamps.dt.second.eq(0) & positive_prices & ordered_prices
    stamps = stamps[valid]
    zurich_stamps = stamps + pd.Timedelta(hours=6)
    utc = zurich_stamps.dt.tz_localize("Europe/Zurich", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    if year == TIMESTAMP_CHANGE.year:
        new_york_utc = stamps.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        utc = utc.where(stamps.ge(TIMESTAMP_CHANGE), new_york_utc)
    bars = bars.loc[valid].assign(time=utc).dropna(subset=["time"]).drop_duplicates()
    return bars.loc[~bars["time"].duplicated(keep=False)].set_index("time").sort_index()


def _prepare_session(
    bars: pd.DataFrame, date: pd.Timestamp, opens_at: pd.Timestamp, closes_at: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, pd.Timestamp | str | int | float]]:
    minutes = pd.date_range(opens_at, closes_at, freq="1min", inclusive="left").as_unit(bars.index.unit)
    session_bars = bars.loc[opens_at:minutes[-1]].reindex(minutes)
    minute_counts = session_bars["close"].notna().to_numpy().reshape(-1, INTERVAL_MINUTES).sum(axis=1)
    end_prices = session_bars["close"].to_numpy()[INTERVAL_MINUTES - 1::INTERVAL_MINUTES]
    boundary_prices = np.r_[session_bars["open"].iat[0], end_prices]
    returns = np.diff(np.log(boundary_prices))
    complete = np.isfinite(returns).all()
    interval_ends = minutes[INTERVAL_MINUTES - 1::INTERVAL_MINUTES] + pd.Timedelta(minutes=1)
    intraday = pd.DataFrame({
        "session_date": date.strftime("%Y-%m-%d"),
        "interval_end_utc": interval_ends.strftime(UTC_FORMAT),
        "slot": np.arange(1, len(returns) + 1),
        "start_price": boundary_prices[:-1],
        "end_price": end_prices,
        "source_minutes": minute_counts,
        "log_return": returns,
    })
    daily = {
        "session_date": date,
        "open_utc": opens_at.strftime(UTC_FORMAT),
        "close_utc": closes_at.strftime(UTC_FORMAT),
        "expected_minutes": len(minutes),
        "observed_minutes": int(minute_counts.sum()),
        "expected_5min_returns": len(returns),
        "observed_5min_returns": int(np.isfinite(returns).sum()),
        "histdata_close": end_prices[-1],
        "realized_variance": np.square(returns).sum() if complete else np.nan,
        "bipower_variation": (np.pi / 2) * np.abs(returns[1:] * returns[:-1]).sum() if complete else np.nan,
    }
    return intraday, daily


def _add_daily_fields(daily: pd.DataFrame, raw_dir: Path) -> None:
    fred = pd.read_csv(raw_dir / "fred_sp500_daily_2018_2025.csv", parse_dates=["observation_date"])
    fred_close = pd.to_numeric(fred.set_index("observation_date")["SP500"], errors="coerce")
    daily["fred_close"] = fred_close.where(np.isfinite(fred_close) & fred_close.gt(0))
    daily["histdata_close_log_return"] = np.log(daily["histdata_close"]).diff()
    daily["fred_close_log_return"] = np.log(daily["fred_close"]).diff()
    regular_session = daily["expected_minutes"].eq(REGULAR_SESSION_MINUTES)
    daily["coverage_pass"] = regular_session & daily["observed_minutes"].ge(MINUTE_COVERAGE_THRESHOLD)
    daily["complete_regular_session"] = daily["coverage_pass"] & daily["observed_5min_returns"].eq(daily["expected_5min_returns"])
    daily["proposed_split"] = daily.index.year.map(SPLIT_BY_YEAR)
    daily["source_review"] = daily.index.isin(SOURCE_REVIEW_DATES)
    daily["close_comparison_valid"] = daily["histdata_close_log_return"].notna() & daily["fred_close_log_return"].notna()
    daily["primary_sample_candidate"] = daily["complete_regular_session"] & daily["proposed_split"].isin(PRIMARY_SPLITS)


def summarize_data_quality(daily: pd.DataFrame) -> pd.DataFrame:
    regular = daily["expected_minutes"].eq(REGULAR_SESSION_MINUTES)
    reasons = np.select(
        [~regular, ~daily["coverage_pass"], ~daily["complete_regular_session"], ~daily["primary_sample_candidate"]],
        ["short_session", "insufficient_minute_coverage", "missing_5min_returns", "outside_primary_split"],
        default="",
    )
    exclusions = pd.Series(reasons, index=daily.index)
    groups = [
        ("year", daily.groupby(daily.index.year, sort=True)),
        ("split", daily.groupby("proposed_split", sort=False)),
    ]
    rows = []
    for group_type, group_samples in groups:
        for period, sample in group_samples:
            paired = sample.loc[sample["close_comparison_valid"]]
            histdata = paired["histdata_close_log_return"]
            fred = paired["fred_close_log_return"]
            rows.append({
                "group_type": group_type,
                "period": period,
                "exclusion_reason": "",
                "sessions": len(sample),
                "expected_minutes": sample["expected_minutes"].sum(),
                "observed_minutes": sample["observed_minutes"].sum(),
                "expected_5min_returns": sample["expected_5min_returns"].sum(),
                "observed_5min_returns": sample["observed_5min_returns"].sum(),
                "coverage_pass_sessions": sample["coverage_pass"].sum(),
                "complete_regular_sessions": sample["complete_regular_session"].sum(),
                "primary_sample_sessions": sample["primary_sample_candidate"].sum(),
                "source_review_sessions": sample["source_review"].sum(),
                "matched_close_returns": len(paired),
                "close_return_correlation": histdata.corr(fred) if len(paired) > 1 else np.nan,
                "median_abs_close_return_difference": (histdata - fred).abs().median(),
            })
            excluded = exclusions.loc[sample.index]
            for reason, count in excluded[excluded.ne("")].value_counts().items():
                rows.append({"group_type": group_type, "period": period, "exclusion_reason": reason, "sessions": count})
    return pd.DataFrame(rows)


def prepare_data(
    raw_dir: Path, processed_dir: Path, *, quality_report: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = f"{min(SPLIT_BY_YEAR)}-01-01"
    end = f"{max(SPLIT_BY_YEAR)}-12-31"
    schedule = get_calendar("XNYS", start=start, end=end).schedule
    intraday_frames = []
    daily_rows = []
    for year in SPLIT_BY_YEAR:
        bars = _read_histdata(raw_dir, year)
        for date, opens_at, closes_at in schedule.loc[str(year), ["open", "close"]].itertuples(name=None):
            intraday, daily = _prepare_session(bars, date, opens_at, closes_at)
            intraday_frames.append(intraday)
            daily_rows.append(daily)
    intraday = pd.concat(intraday_frames, ignore_index=True)
    daily = pd.DataFrame(daily_rows).set_index("session_date")
    _add_daily_fields(daily, raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed_dir) as temporary_dir:
        intraday_file = Path(temporary_dir) / "histdata_5min.csv.gz"
        daily_file = Path(temporary_dir) / "daily_sessions.csv"
        intraday.to_csv(intraday_file, index=False, compression={"method": "gzip", "mtime": 0})
        daily.to_csv(daily_file, date_format="%Y-%m-%d")
        intraday_file.replace(processed_dir / intraday_file.name)
        daily_file.replace(processed_dir / daily_file.name)
    if quality_report is not None:
        quality_report.parent.mkdir(parents=True, exist_ok=True)
        summarize_data_quality(daily).to_csv(quality_report, index=False)
    return intraday, daily


def main() -> None:
    parser = ArgumentParser(description="Prepare SPX/USD returns and NYSE session statistics.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_DIR / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_DIR / "data" / "processed")
    parser.add_argument("--quality-report", type=Path, help="Optional path for the data quality CSV.")
    args = parser.parse_args()
    intraday, daily = prepare_data(args.raw_dir, args.processed_dir, quality_report=args.quality_report)
    print(f"Prepared {len(intraday):,} five-minute intervals and {len(daily):,} NYSE sessions.")


if __name__ == "__main__":
    main()
