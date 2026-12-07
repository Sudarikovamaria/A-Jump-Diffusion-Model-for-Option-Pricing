from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta
from itertools import pairwise
from math import isfinite

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from .kou import KouParameters, call_price, put_price
from .market import (
    FuturesContract,
    HedgingEpisode,
    MarketSnapshot,
    OptionContract,
    Quote,
    _utc,
)
from .scenarios import Scenario


def _simulate_futures_prices(
    initial_price: float, year_steps: NDArray[np.float64], parameters: KouParameters, rng: Generator,
) -> NDArray[np.float64]:
    expected_jumps = parameters.jump_intensity * year_steps
    upward_counts = rng.poisson(expected_jumps * parameters.up_probability)
    downward_counts = rng.poisson(expected_jumps * (1 - parameters.up_probability))
    upward_jumps = rng.gamma(upward_counts, 1 / parameters.eta_up)
    downward_jumps = rng.gamma(downward_counts, 1 / parameters.eta_down)
    drift = -parameters.sigma**2 / 2 - parameters.jump_intensity * parameters.jump_compensator
    diffusion = parameters.sigma * np.sqrt(year_steps) * rng.standard_normal(year_steps.size)
    log_returns = drift * year_steps + diffusion + upward_jumps - downward_jumps
    return initial_price * np.exp(np.cumsum(log_returns))


def _quote(mid: float, spread_bps: float) -> Quote:
    half_spread = mid * (spread_bps / 20_000)
    return Quote(mid - half_spread, mid + half_spread)


def _snapshot(
    timestamp: datetime, futures_price: float, options: Sequence[OptionContract], rate: float, scenario: Scenario,
) -> MarketSnapshot:
    quotes = {}
    fixings = {}
    for option in options:
        if option.expiration == timestamp:
            fixings[option.contract_id] = futures_price
        elif timestamp < option.expiration:
            price_option = call_price if option.option_type == "call" else put_price
            maturity = option.time_to_expiry(timestamp)
            mid = price_option(futures_price, option.strike, maturity, rate, scenario.parameters)
            quotes[option.contract_id] = _quote(mid, scenario.spreads.options_bps)
    futures_quote = _quote(futures_price, scenario.spreads.futures_bps)
    return MarketSnapshot(timestamp, futures_quote, quotes, rate, fixings)


def simulate_episodes(
    scenario: Scenario,
    *,
    futures_contract: FuturesContract,
    target_option: OptionContract,
    hedge_options: Sequence[OptionContract],
    timestamps: Sequence[datetime],
    initial_futures_price: float,
    rate: float,
    n_paths: int,
    rng: Generator,
) -> Iterator[HedgingEpisode]:
    times = tuple(map(_utc, timestamps))
    if len(times) < 2:
        raise ValueError("Provide at least the opening and closing times.")
    year_steps = np.array([(end - start) / timedelta(days=365) for start, end in pairwise(times)])
    if np.any(year_steps <= 0):
        raise ValueError("Simulation timestamps must be strictly increasing.")
    if not (isfinite(initial_futures_price) and initial_futures_price > 0):
        raise ValueError("The initial futures price must be finite and positive.")
    if n_paths < 1:
        raise ValueError("The number of paths must be positive.")
    hedge_options = tuple(hedge_options)
    options = (target_option, *hedge_options)
    opening_time, closing_time = times[0], times[-1]
    if any(opening_time < option.expiration <= closing_time and option.expiration not in times for option in hedge_options):
        raise ValueError("Hedge option expirations during the episode must be on the simulation grid.")
    opening = _snapshot(opening_time, initial_futures_price, options, rate, scenario)
    for index in range(1, n_paths + 1):
        prices = _simulate_futures_prices(initial_futures_price, year_steps, scenario.parameters, rng)
        snapshots = [opening]
        for timestamp, price in zip(times[1:], prices, strict=True):
            snapshots.append(_snapshot(timestamp, float(price), options, rate, scenario))
        yield HedgingEpisode(f"{scenario.name}:{index}", futures_contract, target_option, hedge_options, closing_time, snapshots)
