"""Direction, volatility (EWMA & log-HAR-GK Ridge OLS), regime, and composite quant forecasters."""

from __future__ import annotations

import bisect
import math
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any, ClassVar

import numpy as np

from wiib_common.market import KlineBar
from wiib_common.schemas import CamelModel
from wiib_quant.research.factors import (
    ContinuousFactorVector,
    FactorMath,
    ForecastHorizon,
    RealizedVarianceSeries,
    VolatilityEstimator,
)
from wiib_quant.strategy.protocols import CryptoIndicatorCalculatorProtocol

_Q8 = Decimal("0.00000001")
_Q4 = Decimal("0.0001")
_Q2 = Decimal("0.01")


# ==================== Enums & Value Types ====================


class MarketRegime(StrEnum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    SHOCK = "SHOCK"


class VolState(StrEnum):
    LOW = "LOW"
    MID = "MID"
    HIGH = "HIGH"


class VolatilityRiskTier(StrEnum):
    UNKNOWN = "UNKNOWN"
    QUIET = "QUIET"
    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    STRESSED = "STRESSED"


@dataclass(frozen=True, slots=True)
class Forecast:
    """Single-output direction forecast (`direction` in {-1, 0, +1}, `confidence` in [0, 1])."""

    direction: int
    confidence: float

    @classmethod
    def flat(cls) -> Forecast:
        return cls(0, 0.0)


@dataclass(frozen=True, slots=True)
class RegimeVerdict:
    regime: MarketRegime
    confidence: float


@dataclass(frozen=True, slots=True)
class ResearchFeatures:
    """Point-in-time feature bundle passed to all research forecasters."""

    bars_up_to_now: Sequence[KlineBar]
    continuous_factors: ContinuousFactorVector = ContinuousFactorVector()

    def inferred_bar_millis(self) -> int:
        if not self.bars_up_to_now or len(self.bars_up_to_now) < 2:
            return 0
        interval = self.bars_up_to_now[-1].open_time - self.bars_up_to_now[-2].open_time
        return interval if interval > 0 else 0


@dataclass(frozen=True, slots=True)
class TrainingSample:
    """Point-in-time training sample (`features` + triple-barrier return + realized forward return + regime)."""

    features: ResearchFeatures
    realized_long_return: Decimal
    realized_forward_return: float = 0.0
    realized_regime: MarketRegime = MarketRegime.RANGING


# ==================== Volatility State & Risk Context ====================


class VolStateClassifier:
    """Tercile volatility state classifier (`LOW` / `MID` / `HIGH`).

    Boundary values (`vol == low_cut` or `vol == high_cut`) classify as `MID`.
    """

    def __init__(self, sorted_ascending: Sequence[float], low_cut: float, high_cut: float) -> None:
        self._sorted = list(sorted_ascending)
        self.low_cut = low_cut
        self.high_cut = high_cut

    @classmethod
    def from_history(cls, vols: Sequence[float] | None) -> VolStateClassifier:
        if not vols:
            return cls([], 0.0, float("inf"))
        s = sorted(vols)
        return cls(s, cls._quantile(s, 1.0 / 3.0), cls._quantile(s, 2.0 / 3.0))

    def classify(self, vol: float) -> VolState:
        return self.classify_with_cuts(vol, self.low_cut, self.high_cut)

    @staticmethod
    def classify_with_cuts(vol: float, low_cut: float, high_cut: float) -> VolState:
        if vol < low_cut:
            return VolState.LOW
        if vol > high_cut:
            return VolState.HIGH
        return VolState.MID

    def percentile(self, vol: float) -> float:
        n = len(self._sorted)
        if n == 0:
            return 0.5
        return bisect.bisect_left(self._sorted, vol) / n

    @staticmethod
    def _quantile(sorted_vals: Sequence[float], q: float) -> float:
        idx = int(math.floor(q * (len(sorted_vals) - 1)))
        idx = max(0, min(len(sorted_vals) - 1, idx))
        return sorted_vals[idx]


class VolatilityRiskContext(CamelModel):
    """Point-in-time risk context translating raw horizon sigma into LLM-readable tiers & budget hints."""

    horizon: str
    expected_volatility: float
    expected_move_bps: int
    trailing_percentile: float
    risk_tier: VolatilityRiskTier
    risk_budget_hint: float
    risk_flags: list[str]
    llm_context: str

    MIN_HISTORY_RETURNS: ClassVar[int] = 20

    @classmethod
    def from_sigma(
        cls,
        horizon: ForecastHorizon,
        expected_volatility: float,
        bars_up_to_now: Sequence[KlineBar] | None,
    ) -> VolatilityRiskContext:
        if not math.isfinite(expected_volatility) or expected_volatility < 0.0:
            raise ValueError(f"expected_volatility must be finite non-negative: {expected_volatility}")
        expected_move_bps = int(math.floor(expected_volatility * 10_000.0 + 0.5))
        abs_returns = cls.absolute_horizon_returns(bars_up_to_now, horizon)
        flags: list[str] = []
        if expected_move_bps == 0:
            flags.append("VOL_ZERO")

        if len(abs_returns) < cls.MIN_HISTORY_RETURNS:
            percentile = 0.5
            tier = VolatilityRiskTier.UNKNOWN
            flags.append("VOL_HISTORY_SHORT")
        else:
            percentile = FactorMath.percentile_rank(expected_volatility, abs_returns)
            tier = cls._tier(percentile)
            if tier == VolatilityRiskTier.ELEVATED:
                flags.append("VOL_ELEVATED")
            elif tier == VolatilityRiskTier.STRESSED:
                flags.append("VOL_STRESSED")

        if tier == VolatilityRiskTier.STRESSED:
            hint = 0.50
        elif tier == VolatilityRiskTier.ELEVATED:
            hint = 0.75
        else:
            hint = 1.00

        llm_ctx = (
            f"vol_context{{horizon={horizon.hours}h,expected_move_bps={expected_move_bps},"
            f"trailing_percentile={percentile * 100.0:.1f}%,risk_tier={tier.value},"
            f"risk_budget_hint={hint:.2f},flags={flags}}}"
        )
        return cls(
            horizon=horizon.name,
            expected_volatility=expected_volatility,
            expected_move_bps=expected_move_bps,
            trailing_percentile=percentile,
            risk_tier=tier,
            risk_budget_hint=hint,
            risk_flags=flags,
            llm_context=llm_ctx,
        )

    @staticmethod
    def absolute_horizon_returns(bars: Sequence[KlineBar] | None, horizon: ForecastHorizon | None) -> list[float]:
        if not bars or len(bars) < 2 or horizon is None:
            return []
        bar_ms = max(bars[-1].open_time - bars[-2].open_time, 0)
        if bar_ms <= 0:
            return []
        horizon_bars = max(1, (horizon.millis + bar_ms - 1) // bar_ms)
        if len(bars) <= horizon_bars:
            return []
        out: list[float] = []
        for i in range(horizon_bars, len(bars)):
            start = float(bars[i - horizon_bars].close)
            end = float(bars[i].close)
            out.append(abs(FactorMath.log_return(end, start)))
        return out

    @staticmethod
    def _tier(percentile: float) -> VolatilityRiskTier:
        if percentile >= 0.95:
            return VolatilityRiskTier.STRESSED
        if percentile >= 0.80:
            return VolatilityRiskTier.ELEVATED
        if percentile <= 0.20:
            return VolatilityRiskTier.QUIET
        return VolatilityRiskTier.NORMAL


class VolatilityRiskSummary(CamelModel):
    """Out-of-sample aggregate summary of `VolatilityRiskContext` instances."""

    n: int
    median_expected_move_bps: int
    p90_expected_move_bps: int
    elevated_or_stressed_share: float
    stressed_share: float
    tier_counts: dict[str, int]
    llm_context: str

    @classmethod
    def from_contexts(cls, contexts: Sequence[VolatilityRiskContext] | None) -> VolatilityRiskSummary:
        rows = [c for c in (contexts or ()) if c is not None]
        n = len(rows)
        if n == 0:
            return cls(
                n=0,
                median_expected_move_bps=0,
                p90_expected_move_bps=0,
                elevated_or_stressed_share=0.0,
                stressed_share=0.0,
                tier_counts={},
                llm_context="vol_context_summary{n=0}",
            )
        moves = sorted(c.expected_move_bps for c in rows)
        counts: dict[VolatilityRiskTier, int] = {}
        for c in rows:
            counts[c.risk_tier] = counts.get(c.risk_tier, 0) + 1
        elevated = counts.get(VolatilityRiskTier.ELEVATED, 0) + counts.get(VolatilityRiskTier.STRESSED, 0)
        stressed = counts.get(VolatilityRiskTier.STRESSED, 0)
        median = cls._percentile(moves, 0.50)
        p90 = cls._percentile(moves, 0.90)
        elevated_share = elevated / n
        stressed_share = stressed / n
        tier_counts_str = {k.value: v for k, v in counts.items()}
        llm_ctx = (
            f"vol_context_summary{{n={n},median_expected_move_bps={median},"
            f"p90_expected_move_bps={p90},elevated_or_stressed={elevated_share * 100.0:.1f}%,"
            f"stressed={stressed_share * 100.0:.1f}%}}"
        )
        return cls(
            n=n,
            median_expected_move_bps=median,
            p90_expected_move_bps=p90,
            elevated_or_stressed_share=elevated_share,
            stressed_share=stressed_share,
            tier_counts=tier_counts_str,
            llm_context=llm_ctx,
        )

    @staticmethod
    def _percentile(sorted_vals: Sequence[int], q: float) -> int:
        if not sorted_vals:
            return 0
        idx = math.ceil(q * len(sorted_vals)) - 1
        idx = max(0, min(idx, len(sorted_vals) - 1))
        return sorted_vals[idx]


@dataclass(frozen=True, slots=True)
class MultiOutputForecast:
    """Simultaneous vol + regime + direction output from `QuantCoreForecaster`."""

    horizon: ForecastHorizon
    expected_volatility: float
    volatility_context: VolatilityRiskContext
    regime: MarketRegime
    regime_confidence: float
    direction: Forecast


# ==================== Forecaster Interfaces ====================


class Forecaster(ABC):
    """Single-output direction forecaster SPI."""

    def fit(self, train_samples: Sequence[TrainingSample]) -> Forecaster:
        return self

    @abstractmethod
    def forecast(self, features: ResearchFeatures) -> Forecast: ...

    @abstractmethod
    def name(self) -> str: ...


class VolForecaster(ABC):
    """Volatility forecaster SPI returning expected sigma."""

    def fit(self, train_samples: Sequence[TrainingSample]) -> VolForecaster:
        return self

    @abstractmethod
    def forecast_sigma(self, features: ResearchFeatures) -> float: ...

    @abstractmethod
    def name(self) -> str: ...


class RegimeForecaster(ABC):
    """Market regime forecaster SPI."""

    def fit(self, train_samples: Sequence[TrainingSample]) -> RegimeForecaster:
        return self

    @abstractmethod
    def forecast_regime(self, features: ResearchFeatures) -> RegimeVerdict: ...

    @abstractmethod
    def name(self) -> str: ...


class MultiOutputForecaster(ABC):
    """Multi-output forecaster SPI emitting vol, regime, and direction."""

    def fit(self, train_samples: Sequence[TrainingSample]) -> MultiOutputForecaster:
        return self

    @abstractmethod
    def forecast(self, features: ResearchFeatures) -> MultiOutputForecast: ...

    @abstractmethod
    def name(self) -> str: ...

    def as_direction_forecaster(self) -> Forecaster:
        outer = self

        class _Adapter(Forecaster):
            def __init__(self, inner: MultiOutputForecaster) -> None:
                self._inner = inner

            def fit(self, train_samples: Sequence[TrainingSample]) -> Forecaster:
                return _Adapter(self._inner.fit(train_samples))

            def forecast(self, features: ResearchFeatures) -> Forecast:
                return self._inner.forecast(features).direction

            def name(self) -> str:
                return f"{self._inner.name()}#dir"

        return _Adapter(outer)


# ==================== Direction Forecasters ====================


class EwmaMomentumForecaster(Forecaster):
    """Stateless EMA(fast) - EMA(slow) price momentum baseline (default 12, 26)."""

    def __init__(self, fast: int = 12, slow: int = 26) -> None:
        self.fast = fast
        self.slow = slow

    def forecast(self, features: ResearchFeatures) -> Forecast:
        bars = features.bars_up_to_now if features is not None else ()
        if len(bars) < self.slow:
            return Forecast.flat()
        ef = self._ema_close(bars, self.fast)
        es = self._ema_close(bars, self.slow)
        if not math.isfinite(ef) or not math.isfinite(es) or es == 0.0:
            return Forecast.flat()
        spread = (ef - es) / es
        direction = 1 if spread > 0.0 else (-1 if spread < 0.0 else 0)
        conf = min(1.0, abs(spread) * 100.0)
        return Forecast(direction, conf)

    @staticmethod
    def _ema_close(bars: Sequence[KlineBar], period: int) -> float:
        if len(bars) < period:
            return math.nan
        ema = sum(float(bars[i].close) for i in range(period)) / period
        k = 2.0 / (period + 1.0)
        for i in range(period, len(bars)):
            ema = float(bars[i].close) * k + ema * (1.0 - k)
        return ema

    def name(self) -> str:
        return f"ewma_momentum_{self.fast}_{self.slow}"


class ContinuousFactorForecaster(Forecaster):
    """Walk-forward IC-weighted 5-factor tanh direction forecaster (`continuous_factor_ic`)."""

    FACTOR_COUNT: int = 5
    MIN_TRAIN_SAMPLES: int = 5
    DEFAULT_EPSILON: float = 0.05

    def __init__(
        self,
        name: str = "continuous_factor_ic",
        epsilon: float = DEFAULT_EPSILON,
        means: Sequence[float] | None = None,
        scales: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
        trained: bool = False,
    ) -> None:
        self._name = name
        self._epsilon = epsilon
        self._means = list(means) if means is not None else [0.0] * self.FACTOR_COUNT
        self._scales = list(scales) if scales is not None else [0.0] * self.FACTOR_COUNT
        self._weights = list(weights) if weights is not None else [0.0] * self.FACTOR_COUNT
        self._trained = trained

    @classmethod
    def defaults(cls) -> ContinuousFactorForecaster:
        return cls()

    def fit(self, train_samples: Sequence[TrainingSample]) -> ContinuousFactorForecaster:
        if not train_samples or len(train_samples) < self.MIN_TRAIN_SAMPLES:
            return ContinuousFactorForecaster(self._name, self._epsilon)

        xs: list[tuple[float, ...]] = []
        ys: list[float] = []
        mean_x = [0.0] * self.FACTOR_COUNT
        mean_y = 0.0

        for sample in train_samples:
            if sample is None or sample.features is None:
                continue
            y = float(sample.realized_long_return)
            if not math.isfinite(y):
                continue
            vals = sample.features.continuous_factors.as_tuple()
            clean = tuple(x if math.isfinite(x) else 0.0 for x in vals)
            xs.append(clean)
            ys.append(y)
            for j in range(self.FACTOR_COUNT):
                mean_x[j] += clean[j]
            mean_y += y

        n = len(ys)
        if n < self.MIN_TRAIN_SAMPLES:
            return ContinuousFactorForecaster(self._name, self._epsilon)

        mean_x = [m / n for m in mean_x]
        mean_y /= n

        ss_x = [0.0] * self.FACTOR_COUNT
        cov_xy = [0.0] * self.FACTOR_COUNT
        ss_y = 0.0
        for i in range(n):
            dy = ys[i] - mean_y
            ss_y += dy * dy
            for j in range(self.FACTOR_COUNT):
                dx = xs[i][j] - mean_x[j]
                ss_x[j] += dx * dx
                cov_xy[j] += dx * dy

        scales = [math.sqrt(ss_x[j] / (n - 1)) if n >= 2 else 0.0 for j in range(self.FACTOR_COUNT)]
        weights = [self._correlation(cov_xy[j], ss_x[j], ss_y) for j in range(self.FACTOR_COUNT)]
        return ContinuousFactorForecaster(self._name, self._epsilon, mean_x, scales, weights, trained=True)

    def forecast(self, features: ResearchFeatures) -> Forecast:
        if not self._trained or features is None:
            return Forecast.flat()
        vals = features.continuous_factors.as_tuple()
        score = 0.0
        weight_sum = 0.0
        for j in range(self.FACTOR_COUNT):
            w = self._weights[j]
            sc = self._scales[j]
            if w == 0.0 or sc <= 0.0:
                continue
            x = vals[j]
            if not math.isfinite(x):
                continue
            z = (x - self._means[j]) / sc
            score += w * math.tanh(z)
            weight_sum += abs(w)
        if weight_sum == 0.0:
            return Forecast.flat()
        s = score / weight_sum
        if s > self._epsilon:
            return Forecast(1, min(1.0, abs(s)))
        if s < -self._epsilon:
            return Forecast(-1, min(1.0, abs(s)))
        return Forecast.flat()

    @staticmethod
    def _correlation(cov_xy: float, ss_x: float, ss_y: float) -> float:
        if ss_x <= 0.0 or ss_y <= 0.0:
            return 0.0
        corr = cov_xy / math.sqrt(ss_x * ss_y)
        return max(-1.0, min(1.0, corr)) if math.isfinite(corr) else 0.0

    def name(self) -> str:
        return self._name


# ==================== Volatility Forecasters ====================


class EwmaVolForecaster(VolForecaster):
    """Per-bar EWMA volatility forecaster (`lam = 0.94`)."""

    def __init__(self, lam: float = 0.94) -> None:
        self.lam = lam

    def forecast_sigma(self, features: ResearchFeatures) -> float:
        bars = features.bars_up_to_now if features is not None else ()
        return VolatilityEstimator.ewma_volatility(bars, self.lam)

    def name(self) -> str:
        return f"ewma_vol({self.lam:.2f})"


class HarRvVolForecaster(VolForecaster):
    """Log-HAR-GK volatility forecaster using 1h/6h/24h GK variance windows + Ridge OLS (1e-8).

    Uses `numpy` for vectorized feature construction & 4x4 Ridge normal equations, applying
    exact lognormal bias correction `exp(beta @ x_now + 0.5 * resid_var)` (`df = n - 4`).
    Falls back to `fallback` (default `EwmaVolForecaster(0.94)`) when observations are
    insufficient or normal matrix is ill-conditioned.
    """

    VAR_FLOOR: float = 1e-12
    RIDGE: float = 1e-8
    COEFFICIENTS: int = 4
    DEFAULT_BAR_MILLIS: int = 5 * 60_000

    def __init__(
        self,
        short_window: int,
        medium_window: int,
        long_window: int,
        min_observations: int,
        fallback: VolForecaster,
    ) -> None:
        if short_window < 1 or medium_window < short_window or long_window < medium_window:
            raise ValueError("HAR windows must satisfy 1 <= short <= medium <= long")
        if min_observations < self.COEFFICIENTS:
            raise ValueError(f"min_observations must be >= {self.COEFFICIENTS}")
        if fallback is None:
            raise ValueError("fallback must not be None")
        self.short_window = short_window
        self.medium_window = medium_window
        self.long_window = long_window
        self.min_observations = min_observations
        self.fallback = fallback

    @classmethod
    def gk_defaults(cls, fallback_lambda: float = 0.94, bar_millis: int = DEFAULT_BAR_MILLIS) -> HarRvVolForecaster:
        bm = bar_millis if bar_millis > 0 else cls.DEFAULT_BAR_MILLIS

        def _bars(hours: int) -> int:
            return max(1, (hours * 3_600_000 + bm - 1) // bm)

        return cls(
            short_window=_bars(1),
            medium_window=_bars(6),
            long_window=_bars(24),
            min_observations=_bars(12),
            fallback=EwmaVolForecaster(fallback_lambda),
        )

    def forecast_sigma(self, features: ResearchFeatures) -> float:
        bars = features.bars_up_to_now if features is not None else ()
        fallback_sigma = self.fallback.forecast_sigma(features)
        if len(bars) < 2:
            return fallback_sigma

        rv = np.asarray(RealizedVarianceSeries.per_bar_garman_klass(bars), dtype=np.float64)
        n_rv = rv.shape[0]
        if n_rv < self.long_window + self.min_observations:
            return fallback_sigma

        # Prefix sums of GK variance for O(N) rolling means
        prefix = np.empty(n_rv + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(rv, out=prefix[1:])

        targets = np.arange(self.long_window, n_rv, dtype=np.int64)
        n_obs = targets.shape[0]
        if n_obs < self.min_observations:
            return fallback_sigma

        x_mat = np.empty((n_obs, self.COEFFICIENTS), dtype=np.float64)
        x_mat[:, 0] = 1.0
        x_mat[:, 1] = np.log(np.maximum((prefix[targets] - prefix[targets - self.short_window]) / self.short_window, self.VAR_FLOOR))
        x_mat[:, 2] = np.log(np.maximum((prefix[targets] - prefix[targets - self.medium_window]) / self.medium_window, self.VAR_FLOOR))
        x_mat[:, 3] = np.log(np.maximum((prefix[targets] - prefix[targets - self.long_window]) / self.long_window, self.VAR_FLOOR))
        y_vec = np.log(np.maximum(rv[targets], self.VAR_FLOOR))

        xtx = x_mat.T @ x_mat
        xty = x_mat.T @ y_vec
        for j in range(1, self.COEFFICIENTS):
            xtx[j, j] += self.RIDGE

        beta = self._solve_4x4(xtx, xty)
        if beta is None:
            return fallback_sigma

        current = np.array(
            [
                1.0,
                math.log(max((prefix[n_rv] - prefix[n_rv - self.short_window]) / self.short_window, self.VAR_FLOOR)),
                math.log(max((prefix[n_rv] - prefix[n_rv - self.medium_window]) / self.medium_window, self.VAR_FLOOR)),
                math.log(max((prefix[n_rv] - prefix[n_rv - self.long_window]) / self.long_window, self.VAR_FLOOR)),
            ],
            dtype=np.float64,
        )

        fitted = x_mat @ beta
        residuals = y_vec - fitted
        df = n_obs - self.COEFFICIENTS
        resid_var = float(np.dot(residuals, residuals) / df) if df > 0 else 0.0

        log_var = float(np.dot(beta, current))
        variance = math.exp(log_var + 0.5 * resid_var)
        if not math.isfinite(variance) or variance <= 0.0:
            return fallback_sigma
        return math.sqrt(max(variance, self.VAR_FLOOR))

    @staticmethod
    def _solve_4x4(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
        """Partial-pivot 4x4 Gaussian elimination matching Java's `< 1e-12` pivot guard."""
        m = np.empty((4, 5), dtype=np.float64)
        m[:, :4] = a
        m[:, 4] = b
        for pivot in range(4):
            best = pivot + int(np.argmax(np.abs(m[pivot:, pivot])))
            if abs(m[best, pivot]) < 1e-12:
                return None
            if best != pivot:
                m[[pivot, best]] = m[[best, pivot]]
            m[pivot, pivot:] /= m[pivot, pivot]
            for r in range(4):
                if r == pivot:
                    continue
                factor = m[r, pivot]
                m[r, pivot:] -= factor * m[pivot, pivot:]
        beta = m[:, 4]
        return beta if np.all(np.isfinite(beta)) else None

    def name(self) -> str:
        return f"har_rv_gk({self.short_window},{self.medium_window},{self.long_window})"


class HorizonScaledVolForecaster(VolForecaster):
    """Scales per-bar volatility forecast to target horizon via `sigma * sqrt(horizon_ms / bar_ms)`."""

    def __init__(self, base: VolForecaster, horizon: ForecastHorizon) -> None:
        if base is None:
            raise ValueError("base vol forecaster must not be None")
        if horizon is None:
            raise ValueError("horizon must not be None")
        self.base = base
        self.horizon = horizon

    def fit(self, train_samples: Sequence[TrainingSample]) -> HorizonScaledVolForecaster:
        return HorizonScaledVolForecaster(self.base.fit(train_samples), self.horizon)

    def forecast_sigma(self, features: ResearchFeatures) -> float:
        return self.scale(self.base.forecast_sigma(features), features, self.horizon)

    def name(self) -> str:
        return f"horizon_scaled({self.horizon.hours}h,{self.base.name()})"

    @staticmethod
    def scale(sigma: float, features: ResearchFeatures | None, horizon: ForecastHorizon | None) -> float:
        if not math.isfinite(sigma) or sigma <= 0.0 or features is None or horizon is None:
            return sigma
        bar_ms = features.inferred_bar_millis()
        if bar_ms <= 0:
            return sigma
        periods = horizon.millis / bar_ms
        if not math.isfinite(periods) or periods <= 0.0:
            return sigma
        return sigma * math.sqrt(periods)


# ==================== Indicator Adapter & Regime Forecasters ====================


def _wilder_rma_series(values: Sequence[float], period: int) -> list[float]:
    if len(values) < period:
        return []
    out: list[float] = []
    avg = sum(values[:period]) / period
    out.append(avg)
    for i in range(period, len(values)):
        avg = (avg * (period - 1) + values[i]) / period
        out.append(avg)
    return out


def _fallback_research_snapshot(bars: Sequence[KlineBar]) -> dict[str, Any]:
    """Exact Wilder ATR(14) + atr_spike_ratio + Wilder ADX(14)/+DI/-DI fallback when calculator isn't injected."""
    n = len(bars)
    if n < 30:
        return {}
    tr: list[float] = []
    plus_dm: list[float] = []
    minus_dm: list[float] = []
    for i in range(1, n):
        h = float(bars[i].high)
        lo = float(bars[i].low)
        ph = float(bars[i - 1].high)
        pl = float(bars[i - 1].low)
        pc = float(bars[i - 1].close)
        tr.append(max(h - lo, abs(h - pc), abs(lo - pc)))
        up = h - ph
        down = pl - lo
        plus_dm.append(up if (up > down and up > 0.0) else 0.0)
        minus_dm.append(down if (down > up and down > 0.0) else 0.0)

    atr_series = _wilder_rma_series(tr, 14)
    plus_rma = _wilder_rma_series(plus_dm, 14)
    minus_rma = _wilder_rma_series(minus_dm, 14)

    out: dict[str, Any] = {}
    if atr_series:
        atr_last = atr_series[-1]
        out["atr14"] = Decimal(str(atr_last)).quantize(_Q8, rounding=ROUND_HALF_UP)
        out["atr14_closed"] = out["atr14"]
        # atr_mean_30_closed: mean of up to 30 closed ATRs immediately preceding last closed ATR
        if len(atr_series) >= 31:
            prev_30 = atr_series[-31:-1]
            mean_30 = sum(prev_30) / len(prev_30)
            out["atr_mean_30_closed"] = Decimal(str(mean_30)).quantize(_Q8, rounding=ROUND_HALF_UP)
            if mean_30 > 0.0:
                out["atr_spike_ratio"] = Decimal(str(atr_last / mean_30)).quantize(_Q4, rounding=ROUND_HALF_UP)

    if len(atr_series) >= 14 and len(plus_rma) == len(atr_series) and len(minus_rma) == len(atr_series):
        dx_series: list[float] = []
        last_pdi = 0.0
        last_mdi = 0.0
        for a, pdm, mdm in zip(atr_series, plus_rma, minus_rma, strict=True):
            if a <= 0.0:
                pdi = 0.0
                mdi = 0.0
                dx = 0.0
            else:
                pdi = 100.0 * pdm / a
                mdi = 100.0 * mdm / a
                denom = pdi + mdi
                dx = (100.0 * abs(pdi - mdi) / denom) if denom > 0.0 else 0.0
            dx_series.append(dx)
            last_pdi = pdi
            last_mdi = mdi
        adx_series = _wilder_rma_series(dx_series, 14)
        if adx_series:
            out["adx"] = Decimal(str(adx_series[-1])).quantize(_Q2, rounding=ROUND_HALF_UP)
            out["plus_di"] = Decimal(str(last_pdi)).quantize(_Q2, rounding=ROUND_HALF_UP)
            out["minus_di"] = Decimal(str(last_mdi)).quantize(_Q2, rounding=ROUND_HALF_UP)
    return out


class IndicatorAdapter:
    """Thread-local identity-cached indicator bridge supporting optional injected `CryptoIndicatorCalculator`."""

    _local = threading.local()
    _calculator: CryptoIndicatorCalculatorProtocol | None = None

    @classmethod
    def set_calculator(cls, calculator: CryptoIndicatorCalculatorProtocol | None) -> None:
        cls._calculator = calculator

    @classmethod
    def research_indicators(cls, bars: Sequence[KlineBar] | None) -> dict[str, Any]:
        if not bars or len(bars) < 30:
            return {}
        cache: dict[int, tuple[Sequence[KlineBar], dict[str, Any]]] | None = getattr(cls._local, "cache", None)
        if cache is None:
            cache = {}
            cls._local.cache = cache
        key = id(bars)
        hit = cache.get(key)
        if hit is not None and hit[0] is bars:
            return hit[1]

        if cls._calculator is not None:
            raw_rows = [[b.high, b.low, b.close, b.volume] for b in bars]
            computed = dict(cls._calculator.calc_research_snapshot(raw_rows, True))
        else:
            computed = _fallback_research_snapshot(bars)
        cache[key] = (bars, computed)
        return computed

    @classmethod
    def clear_thread_cache(cls) -> None:
        if hasattr(cls._local, "cache"):
            delattr(cls._local, "cache")


class RegimeClassifier:
    """Pure ADX/ATR regime classifier (`atr_spike>=2 -> SHOCK`, `adx>=50 -> TRENDING`, else `RANGING`)."""

    DEFAULT_TREND_ADX: float = 50.0
    DEFAULT_SHOCK_SPIKE: float = 2.0
    ADX_CONF_FULL: float = 70.0

    @classmethod
    def classify(
        cls,
        indicators: Mapping[str, Any] | None,
        trend_adx: float = DEFAULT_TREND_ADX,
        shock_spike: float = DEFAULT_SHOCK_SPIKE,
    ) -> RegimeVerdict:
        if not indicators:
            return RegimeVerdict(MarketRegime.RANGING, 0.0)
        spike = cls._to_float(indicators.get("atr_spike_ratio"))
        if spike >= shock_spike:
            return RegimeVerdict(MarketRegime.SHOCK, min(1.0, spike / (2.0 * shock_spike)))
        adx = cls._to_float(indicators.get("adx"))
        if adx >= trend_adx:
            plus_di = cls._to_float(indicators.get("plus_di"))
            minus_di = cls._to_float(indicators.get("minus_di"))
            regime = MarketRegime.TRENDING_UP if plus_di >= minus_di else MarketRegime.TRENDING_DOWN
            return RegimeVerdict(regime, min(1.0, adx / cls.ADX_CONF_FULL))
        return RegimeVerdict(MarketRegime.RANGING, max(0.0, 1.0 - adx / trend_adx))

    @staticmethod
    def _to_float(v: Any) -> float:
        if isinstance(v, (int, float, Decimal)):
            return float(v)
        return 0.0


class AdxAtrRegimeForecaster(RegimeForecaster):
    """ADX/ATR current-state regime forecaster (`adx_atr_current`)."""

    def forecast_regime(self, features: ResearchFeatures) -> RegimeVerdict:
        bars = features.bars_up_to_now if features is not None else None
        return RegimeClassifier.classify(IndicatorAdapter.research_indicators(bars))

    def name(self) -> str:
        return "adx_atr_current"


# ==================== Composite Multi-Output Forecaster ====================


class QuantCoreForecaster(MultiOutputForecaster):
    """Composite multi-output forecaster combining VolForecaster + RegimeForecaster + Forecaster."""

    DEFAULT_VOL_LAMBDA: float = 0.94

    def __init__(
        self,
        horizon: ForecastHorizon,
        vol_lambda: float = DEFAULT_VOL_LAMBDA,
        vol_forecaster: VolForecaster | None = None,
        regime_forecaster: RegimeForecaster | None = None,
        direction_forecaster: Forecaster | None = None,
    ) -> None:
        self.horizon = horizon
        self.vol_lambda = vol_lambda
        self.vol_forecaster = vol_forecaster or HorizonScaledVolForecaster(EwmaVolForecaster(vol_lambda), horizon)
        self.regime_forecaster = regime_forecaster or AdxAtrRegimeForecaster()
        self.direction_forecaster = direction_forecaster or EwmaMomentumForecaster(12, 26)

    @classmethod
    def defaults(
        cls,
        horizon: ForecastHorizon,
        direction_forecaster: Forecaster | None = None,
    ) -> QuantCoreForecaster:
        return cls(horizon=horizon, direction_forecaster=direction_forecaster)

    @classmethod
    def har_rv_gk(
        cls,
        horizon: ForecastHorizon,
        decision_bar_millis: int = 5 * 60_000,
    ) -> QuantCoreForecaster:
        return cls(
            horizon=horizon,
            vol_lambda=cls.DEFAULT_VOL_LAMBDA,
            vol_forecaster=HorizonScaledVolForecaster(
                HarRvVolForecaster.gk_defaults(cls.DEFAULT_VOL_LAMBDA, decision_bar_millis),
                horizon,
            ),
            regime_forecaster=AdxAtrRegimeForecaster(),
            direction_forecaster=EwmaMomentumForecaster(12, 26),
        )

    def fit(self, train_samples: Sequence[TrainingSample]) -> QuantCoreForecaster:
        return QuantCoreForecaster(
            horizon=self.horizon,
            vol_lambda=self.vol_lambda,
            vol_forecaster=self.vol_forecaster.fit(train_samples),
            regime_forecaster=self.regime_forecaster.fit(train_samples),
            direction_forecaster=self.direction_forecaster.fit(train_samples),
        )

    def forecast(self, features: ResearchFeatures) -> MultiOutputForecast:
        bars = features.bars_up_to_now
        sigma = self.vol_forecaster.forecast_sigma(features)
        vol_ctx = VolatilityRiskContext.from_sigma(self.horizon, sigma, bars)
        regime = self.regime_forecaster.forecast_regime(features)
        direction = self.direction_forecaster.forecast(features)
        return MultiOutputForecast(
            horizon=self.horizon,
            expected_volatility=sigma,
            volatility_context=vol_ctx,
            regime=regime.regime,
            regime_confidence=regime.confidence,
            direction=direction,
        )

    def name(self) -> str:
        return (
            f"quant_core[vol={self.vol_forecaster.name()},"
            f"regime={self.regime_forecaster.name()},"
            f"dir={self.direction_forecaster.name()}]"
        )
