from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import product
from math import isfinite

from .kou import KouParameters


@dataclass(frozen=True)
class BidAskSpreads:
    futures_bps: float
    options_bps: float

    def __post_init__(self) -> None:
        if not (0 <= self.futures_bps < 20_000 and 0 <= self.options_bps < 20_000):
            raise ValueError("Each bid-ask spread must be between 0 and 20,000 basis points, excluding 20,000.")


@dataclass(frozen=True)
class Scenario:
    name: str
    parameters: KouParameters
    spreads: BidAskSpreads

    def __post_init__(self) -> None:
        if self.parameters.jump_intensity > 0 and self.parameters.up_probability > 0 and self.parameters.eta_up <= 2:
            raise ValueError("The upward jump rate must exceed two for a finite second moment of futures prices.")


def build_scenario_grid(
    base_parameters: KouParameters,
    *,
    jump_intensities: Mapping[str, float],
    jump_size_multipliers: Mapping[str, float],
    spread_levels: Mapping[str, BidAskSpreads],
) -> list[Scenario]:
    if any(not isfinite(multiplier) or multiplier <= 0 for multiplier in jump_size_multipliers.values()):
        raise ValueError("Jump size multipliers must be finite and positive.")
    scenarios = []
    levels = product(jump_intensities.items(), jump_size_multipliers.items(), spread_levels.items())
    for (intensity_label, intensity), (size_label, multiplier), (spread_label, spreads) in levels:
        eta_up = base_parameters.eta_up / multiplier
        eta_down = base_parameters.eta_down / multiplier
        parameters = replace(base_parameters, jump_intensity=intensity, eta_up=eta_up, eta_down=eta_down)
        name = f"intensity_{intensity_label}__size_{size_label}__spread_{spread_label}"
        scenarios.append(Scenario(name, parameters, spreads))
    return scenarios
