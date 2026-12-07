from dataclasses import dataclass

from ..hedging_episode import HedgeContext, HedgePositions
from ..kou import KouParameters, call_delta, put_delta


@dataclass(frozen=True)
class DeltaHedging:
    parameters: KouParameters

    def __call__(self, context: HedgeContext) -> HedgePositions:
        option = context.target_option
        snapshot = context.snapshot
        option_delta = call_delta if option.option_type == "call" else put_delta
        maturity = option.time_to_expiry(snapshot.timestamp)
        delta = option_delta(snapshot.futures_quote.mid, option.strike, maturity, snapshot.rate, self.parameters)
        contracts = delta * option.multiplier / context.futures_contract.multiplier
        return HedgePositions(futures=contracts)
