from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from math import exp, isfinite

from .market import HedgingEpisode, MarketSnapshot, Quote


@dataclass(frozen=True)
class PnLResult:
    net_pnl: float
    transaction_costs: float


def _spread_cost(quantity: float, quote: Quote) -> float:
    return abs(quantity) * ((quote.ask - quote.bid) / 2)


class PnLAccount:
    def __init__(self, episode: HedgingEpisode, initial_cash: float = 0.0) -> None:
        if not isfinite(initial_cash):
            raise ValueError("Initial cash must be finite.")
        self._episode = episode
        self._target_id = episode.target_option.contract_id
        self._options = {option.contract_id: option for option in (episode.target_option, *episode.hedge_options)}
        self._index = 0
        self._cash = initial_cash
        self._cash_benchmark = initial_cash
        self._transaction_costs = 0.0
        self._futures_position = 0.0
        self._option_positions: dict[str, float] = {}
        self._trade(0.0, {self._target_id: -1.0})

    @property
    def snapshot(self) -> MarketSnapshot:
        return self._episode.snapshots[self._index]

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def futures_position(self) -> float:
        return self._futures_position

    @property
    def hedge_positions(self) -> Mapping[str, float]:
        return {key: quantity for key, quantity in self._option_positions.items() if key != self._target_id}

    def rebalance(self, futures_position: float, hedge_positions: Mapping[str, float]) -> None:
        if self.snapshot.timestamp == self._episode.closing_time:
            raise ValueError("At the closing time, call close() to liquidate the account.")
        if not (isfinite(futures_position) and all(map(isfinite, hedge_positions.values()))):
            raise ValueError("Position sizes must be finite.")
        if any(key == self._target_id or key not in self._options for key in hedge_positions):
            raise ValueError("Hedge positions must use the episode's hedge option IDs.")
        positions = {key: quantity for key, quantity in hedge_positions.items() if quantity != 0}
        self._trade(futures_position, {**positions, self._target_id: -1.0})

    def advance(self) -> MarketSnapshot:
        next_index = self._index + 1
        if next_index == len(self._episode.snapshots):
            raise ValueError("The closing snapshot has already been reached.")
        previous = self.snapshot
        current = self._episode.snapshots[next_index]
        year_fraction = (current.timestamp - previous.timestamp) / timedelta(days=365)
        growth = exp(previous.rate * year_fraction)
        futures_change = current.futures_quote.mid - previous.futures_quote.mid
        variation_margin = self._futures_position * self._episode.futures_contract.multiplier * futures_change
        settled_cash = 0.0
        remaining = self._option_positions.copy()
        for option_id, quantity in self._option_positions.items():
            option = self._options[option_id]
            if option.expiration > current.timestamp:
                continue
            fixing = current.expiry_fixings.get(option_id)
            if option.expiration != current.timestamp or fixing is None:
                raise ValueError(f"Missing expiry fixing for held option {option_id}.")
            payoff = fixing - option.strike if option.option_type == "call" else option.strike - fixing
            settled_cash += quantity * option.multiplier * max(payoff, 0.0)
            del remaining[option_id]
        self._cash = self._cash * growth + variation_margin + settled_cash
        self._cash_benchmark *= growth
        self._transaction_costs *= growth
        self._option_positions = remaining
        self._index = next_index
        return current

    def close(self) -> PnLResult:
        if self.snapshot.timestamp != self._episode.closing_time:
            raise ValueError("The account must reach the closing snapshot before liquidation.")
        self._trade(0.0, {})
        return PnLResult(self._cash - self._cash_benchmark, self._transaction_costs)

    def _trade(self, futures_position: float, option_positions: dict[str, float]) -> None:
        snapshot = self.snapshot
        futures_change = (futures_position - self._futures_position) * self._episode.futures_contract.multiplier
        futures_cost = _spread_cost(futures_change, snapshot.futures_quote)
        costs = futures_cost
        cash_flow = -futures_cost
        for option_id, option in self._options.items():
            change = option_positions.get(option_id, 0.0) - self._option_positions.get(option_id, 0.0)
            if change == 0:
                continue
            quote = snapshot.option_quotes.get(option_id)
            if quote is None or option.expiration <= snapshot.timestamp:
                raise ValueError(f"No tradable quote for option {option_id} at {snapshot.timestamp.isoformat()}.")
            quantity = change * option.multiplier
            price = quote.ask if change > 0 else quote.bid
            cash_flow -= quantity * price
            costs += _spread_cost(quantity, quote)
        self._cash += cash_flow
        self._transaction_costs += costs
        self._futures_position = futures_position
        self._option_positions = option_positions
