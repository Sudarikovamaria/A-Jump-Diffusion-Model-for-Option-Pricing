from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from math import isfinite
from types import MappingProxyType
from typing import Literal


def _utc(timestamp: datetime) -> datetime:
    if timestamp.utcoffset() is None:
        raise ValueError("Market timestamps must include a time zone.")
    return timestamp.astimezone(UTC)


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float

    def __post_init__(self) -> None:
        if not (0 <= self.bid <= self.ask and isfinite(self.ask)):
            raise ValueError("A quote must satisfy 0 <= bid <= ask with finite prices.")

    @property
    def mid(self) -> float:
        return self.bid + (self.ask - self.bid) / 2


@dataclass(frozen=True)
class FuturesContract:
    contract_id: str
    expiration: datetime
    multiplier: float

    def __post_init__(self) -> None:
        if not (isfinite(self.multiplier) and self.multiplier > 0):
            raise ValueError("The futures multiplier must be finite and positive.")
        object.__setattr__(self, "expiration", _utc(self.expiration))


@dataclass(frozen=True)
class OptionContract:
    contract_id: str
    underlying_id: str
    strike: float
    expiration: datetime
    option_type: Literal["call", "put"]
    multiplier: float

    def __post_init__(self) -> None:
        if not (isfinite(self.strike) and self.strike > 0):
            raise ValueError("The strike must be finite and positive.")
        if not (isfinite(self.multiplier) and self.multiplier > 0):
            raise ValueError("The option multiplier must be finite and positive.")
        if self.option_type not in ("call", "put"):
            raise ValueError("The option type must be call or put.")
        object.__setattr__(self, "expiration", _utc(self.expiration))

    def time_to_expiry(self, timestamp: datetime) -> float:
        timestamp = _utc(timestamp)
        if timestamp > self.expiration:
            raise ValueError("The option has already expired.")
        return (self.expiration - timestamp) / timedelta(days=365)


@dataclass(frozen=True)
class MarketSnapshot:
    timestamp: datetime
    futures_quote: Quote
    option_quotes: Mapping[str, Quote]
    rate: float
    expiry_fixings: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isfinite(self.rate):
            raise ValueError("The discount rate must be finite.")
        fixings = dict(self.expiry_fixings)
        if any(not (isfinite(price) and price > 0) for price in fixings.values()):
            raise ValueError("Expiry fixings must be finite and positive.")
        object.__setattr__(self, "timestamp", _utc(self.timestamp))
        object.__setattr__(self, "option_quotes", MappingProxyType(dict(self.option_quotes)))
        object.__setattr__(self, "expiry_fixings", MappingProxyType(fixings))


@dataclass(frozen=True)
class HedgingEpisode:
    episode_id: str
    futures_contract: FuturesContract
    target_option: OptionContract
    hedge_options: Sequence[OptionContract]
    closing_time: datetime
    snapshots: Sequence[MarketSnapshot]

    def __post_init__(self) -> None:
        closing_time = _utc(self.closing_time)
        snapshots = tuple(self.snapshots)
        if len(snapshots) < 2:
            raise ValueError("A hedging episode needs opening and closing snapshots.")
        if any(left.timestamp >= right.timestamp for left, right in pairwise(snapshots)):
            raise ValueError("Market snapshots must have strictly increasing timestamps.")
        if snapshots[-1].timestamp != closing_time:
            raise ValueError("The last snapshot must match the episode closing time.")
        if closing_time >= self.target_option.expiration:
            raise ValueError("The episode must close before the target option expires.")
        hedge_options = tuple(self.hedge_options)
        options = (self.target_option, *hedge_options)
        if len({option.contract_id for option in options}) != len(options):
            raise ValueError("Option contract IDs must be unique within an episode.")
        if any(option.underlying_id != self.futures_contract.contract_id for option in options):
            raise ValueError("All options in an episode must reference its futures contract.")
        opening_time = snapshots[0].timestamp
        if any(not opening_time < option.expiration <= self.futures_contract.expiration for option in options):
            raise ValueError("Options must expire after opening and by the futures expiration.")
        object.__setattr__(self, "closing_time", closing_time)
        object.__setattr__(self, "hedge_options", hedge_options)
        object.__setattr__(self, "snapshots", snapshots)
