from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise

from .market import (
    FuturesContract,
    HedgingEpisode,
    MarketSnapshot,
    OptionContract,
    _utc,
)
from .pnl_accounting import PnLAccount, PnLResult


@dataclass(frozen=True)
class HedgePositions:
    futures: float = 0.0
    options: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class HedgeContext:
    snapshot: MarketSnapshot
    futures_contract: FuturesContract
    target_option: OptionContract
    hedge_options: Sequence[OptionContract]
    positions: HedgePositions
    cash: float
    next_trade_time: datetime
    closing_time: datetime
    settlement_times: Sequence[datetime] = ()


HedgingStrategy = Callable[[HedgeContext], HedgePositions]


def run_hedging_episode(
    episode: HedgingEpisode,
    strategy: HedgingStrategy,
    *,
    rebalance_times: Iterable[datetime] | None = None,
    initial_cash: float = 0.0,
) -> PnLResult:
    trading_snapshots = episode.snapshots[:-1]
    trading_times = tuple(snapshot.timestamp for snapshot in trading_snapshots)
    if rebalance_times is not None:
        requested_times = set(map(_utc, rebalance_times))
        if not requested_times.issubset(trading_times):
            raise ValueError("Rebalance times must match episode snapshots before closing.")
        trading_times = tuple(timestamp for timestamp in trading_times if timestamp in requested_times)
    next_trade_times = dict(pairwise((*trading_times, episode.closing_time)))
    settlements = tuple(snapshot.timestamp for snapshot in episode.snapshots)
    indices = {timestamp: index for index, timestamp in enumerate(settlements)}
    account = PnLAccount(episode, initial_cash)
    for snapshot in trading_snapshots:
        if snapshot.timestamp in next_trade_times:
            active_options = tuple(option for option in episode.hedge_options if option.expiration > snapshot.timestamp)
            next_trade = next_trade_times[snapshot.timestamp]
            context = HedgeContext(
                snapshot=snapshot,
                futures_contract=episode.futures_contract,
                target_option=episode.target_option,
                hedge_options=active_options,
                positions=HedgePositions(account.futures_position, account.hedge_positions),
                cash=account.cash,
                next_trade_time=next_trade,
                settlement_times=settlements[indices[snapshot.timestamp] + 1:indices[next_trade] + 1],
                closing_time=episode.closing_time,
            )
            positions = strategy(context)
            account.rebalance(positions.futures, positions.options)
        account.advance()
    return account.close()
