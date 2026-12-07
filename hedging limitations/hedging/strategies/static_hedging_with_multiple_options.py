from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

from ..hedging_episode import HedgeContext, HedgePositions
from ..kou import KouParameters, call_delta, put_delta
from ..market import OptionContract


@lru_cache(maxsize=4096)
def _continuation_delta(
    futures: float, strike: float, maturity: float, rate: float, parameters: KouParameters, is_call: bool,
) -> float:
    option_delta = call_delta if is_call else put_delta
    return option_delta(futures, strike, maturity, rate, parameters)


@dataclass(frozen=True)
class StaticHedgingWithMultipleOptions:
    parameters: KouParameters

    def __call__(self, context: HedgeContext) -> HedgePositions:
        target = context.target_option
        quotes = context.snapshot.option_quotes
        by_strike: dict[float, OptionContract] = {}
        for option in context.hedge_options:
            if (
                option.expiration == context.closing_time
                and option.option_type == target.option_type
                and option.contract_id in quotes
            ):
                existing = by_strike.get(option.strike)
                if existing is None or quotes[option.contract_id].ask < quotes[existing.contract_id].ask:
                    by_strike[option.strike] = option
        strikes = sorted(by_strike)
        if len(strikes) < 2:
            raise ValueError("The static hedge needs at least two quoted strikes expiring at the closing time.")
        boundaries = [strikes[0], *((left + right) / 2 for left, right in pairwise(strikes)), strikes[-1]]
        maturity = target.time_to_expiry(context.closing_time)
        is_call = target.option_type == "call"
        deltas = [
            _continuation_delta(boundary, target.strike, maturity, context.snapshot.rate, self.parameters, is_call)
            for boundary in boundaries
        ]
        positions = {}
        for strike, (left_delta, right_delta) in zip(strikes, pairwise(deltas), strict=True):
            option = by_strike[strike]
            weight = right_delta - left_delta
            positions[option.contract_id] = weight * target.multiplier / option.multiplier
        return HedgePositions(options=positions)
