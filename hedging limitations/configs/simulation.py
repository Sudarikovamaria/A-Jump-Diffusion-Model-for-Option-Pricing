from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from math import sqrt

from hedging.kou import KouParameters
from hedging.market import FuturesContract, OptionContract
from hedging.scenarios import BidAskSpreads, Scenario, build_scenario_grid


@dataclass(frozen=True)
class SimulationConfig:
    opening_time: datetime = datetime(2025, 1, 6, tzinfo=UTC)
    hedge_days: int = 30
    target_expiry_days: int = 90
    futures_expiry_days: int = 120
    rebalance_every_days: int = 1
    jump_reference_days: float = 1.0
    initial_futures_price: float = 100.0
    contract_multiplier: float = 50.0
    target_strike_ratio: float = 1.0
    hedge_strike_ratios: Sequence[float] = (0.90, 0.95, 1.00, 1.05, 1.10)
    rate: float = 0.03
    sigma: float = 0.20
    up_probability: float = 0.40
    base_futures_spread_bps: float = 1.0
    base_option_spread_bps: float = 100.0
    expected_jumps: Mapping[str, float] = field(default_factory=lambda: {"rare": 0.25, "medium": 1.0, "frequent": 3.0})
    jump_size_multipliers: Mapping[str, float] = field(default_factory=lambda: {"small": 0.5, "medium": 1.0, "large": 3.0})
    spread_multipliers: Mapping[str, float] = field(default_factory=lambda: {"narrow": 0.5, "medium": 1.0, "wide": 2.0})
    initial_cash: float = 0.0
    cost_penalty: float = 50.0
    quadratic_position_limit: float = 2.0
    quadratic_trade_limit: float = 1.0
    integration_power: int = 8
    n_paths: int = 1_000
    n_bootstrap: int = 1_000
    tail_probability: float = 0.05
    confidence_level: float = 0.95
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0 < self.hedge_days < self.target_expiry_days <= self.futures_expiry_days:
            raise ValueError("The closing date must precede target expiry, with futures expiry no earlier than target expiry.")
        if self.jump_reference_days <= 0:
            raise ValueError("The reference interval for jump sizes must be positive.")
        if self.rebalance_every_days < 1:
            raise ValueError("The rebalance interval must be at least one day.")
        if min(self.n_paths, self.n_bootstrap) < 2:
            raise ValueError("Use at least two paths and two bootstrap resamples.")

    def timestamps(self) -> list[datetime]:
        return [self.opening_time + timedelta(days=day) for day in range(self.hedge_days + 1)]

    def contracts(self) -> tuple[FuturesContract, OptionContract, list[OptionContract]]:
        closing = self.opening_time + timedelta(days=self.hedge_days)
        target_expiry = self.opening_time + timedelta(days=self.target_expiry_days)
        futures_expiry = self.opening_time + timedelta(days=self.futures_expiry_days)
        futures = FuturesContract("SIM-FUTURES", futures_expiry, self.contract_multiplier)
        target = OptionContract(
            "TARGET-CALL", futures.contract_id, self.initial_futures_price * self.target_strike_ratio,
            target_expiry, "call", self.contract_multiplier,
        )
        hedges = [
            OptionContract(
                f"HEDGE-CALL-{index}", futures.contract_id, self.initial_futures_price * ratio,
                closing, "call", self.contract_multiplier,
            )
            for index, ratio in enumerate(self.hedge_strike_ratios, start=1)
        ]
        return futures, target, hedges

    def scenarios(self) -> list[Scenario]:
        horizon = self.hedge_days / 365
        step = self.jump_reference_days / 365
        base_jump_rate = 1 / (self.sigma * sqrt(step))
        base = KouParameters(self.sigma, 1 / horizon, self.up_probability, base_jump_rate, base_jump_rate)
        intensities = {label: count / horizon for label, count in self.expected_jumps.items()}
        spreads = {
            label: BidAskSpreads(self.base_futures_spread_bps * multiplier, self.base_option_spread_bps * multiplier)
            for label, multiplier in self.spread_multipliers.items()
        }
        return build_scenario_grid(
            base, jump_intensities=intensities, jump_size_multipliers=self.jump_size_multipliers, spread_levels=spreads,
        )


DEFAULT_CONFIG = SimulationConfig()
