"""Continuous point-in-time factors, rolling regression, Garman-Klass range variance, and EWMA volatility."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from wiib_common.market import KlineBar

_TWO_LN2_MINUS_1: float = 2.0 * math.log(2.0) - 1.0


class ForecastHorizon(Enum):
    """Supported evaluation horizons (6h, 12h, 24h)."""

    H6 = 6
    H12 = 12
    H24 = 24

    @property
    def hours(self) -> int:
        return int(self.value)

    @property
    def millis(self) -> int:
        return int(self.value) * 3_600_000

    @property
    def periods_per_year(self) -> int:
        return 8760 // int(self.value)

    @classmethod
    def from_hours(cls, hours: int) -> ForecastHorizon:
        for h in cls:
            if h.value == hours:
                return h
        raise ValueError(f"Unsupported horizon hours (only 6/12/24): {hours}")


# ==================== Core Factor Math & Rolling Regression ====================


class FactorMath:
    """Pure point-in-time statistical primitives for continuous factor construction."""

    @staticmethod
    def z_score(current: float, window: Sequence[float] | None) -> float:
        if not window or len(window) < 2:
            return 0.0
        n = len(window)
        mean = sum(window) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in window) / (n - 1))
        return 0.0 if sd == 0.0 else (current - mean) / sd

    @staticmethod
    def percentile_rank(current: float, window: Sequence[float] | None) -> float:
        if not window:
            return 0.5
        less = 0
        equal = 0
        for v in window:
            if v < current:
                less += 1
            elif v == current:
                equal += 1
        return (less + 0.5 * equal) / len(window)

    @staticmethod
    def log_return(current: float, previous: float) -> float:
        if current <= 0.0 or previous <= 0.0:
            return 0.0
        return math.log(current / previous)

    @staticmethod
    def volatility(returns: Sequence[float] | None) -> float:
        if not returns or len(returns) < 2:
            return 0.0
        n = len(returns)
        mean = sum(returns) / n
        return math.sqrt(sum((v - mean) ** 2 for v in returns) / (n - 1))


class RollingRegression:
    """Point-in-time rolling OLS beta and residual return computation."""

    @staticmethod
    def beta(
        y: Sequence[float] | None,
        x: Sequence[float] | None,
        end_exclusive: int | None = None,
        window: int = 0,
    ) -> float:
        if y is None or x is None:
            return 0.0
        min_len = min(len(y), len(x))
        end = min_len if end_exclusive is None else min(end_exclusive, min_len)
        if window <= 0 or end < 2:
            return 0.0
        start = max(0, end - window)
        n = end - start
        if n < 2:
            return 0.0

        mean_x = sum(x[i] for i in range(start, end)) / n
        mean_y = sum(y[i] for i in range(start, end)) / n
        cov = 0.0
        var_x = 0.0
        for i in range(start, end):
            dx = x[i] - mean_x
            cov += dx * (y[i] - mean_y)
            var_x += dx * dx
        return 0.0 if var_x == 0.0 else cov / var_x

    @staticmethod
    def residual(y: float, x: float, beta_val: float) -> float:
        return y - beta_val * x

    @staticmethod
    def residual_at(
        y: Sequence[float] | None,
        x: Sequence[float] | None,
        index: int,
        beta_window: int,
    ) -> float:
        if y is None or x is None or index < 0 or index >= len(y) or index >= len(x):
            return 0.0
        b = RollingRegression.beta(y, x, index, beta_window)
        return RollingRegression.residual(y[index], x[index], b)


# ==================== Continuous Factors ====================


@dataclass(frozen=True, slots=True)
class ContinuousFactorParams:
    """Continuous factor lookbacks in bar counts."""

    momentum_lookback: int
    reversal_lookback: int
    volume_lookback: int
    amihud_lookback: int
    residual_momentum_lookback: int
    beta_window: int

    @classmethod
    def defaults(cls) -> ContinuousFactorParams:
        return cls.for_bar_millis(5 * 60_000)

    @classmethod
    def for_bar_millis(cls, bar_millis: int) -> ContinuousFactorParams:
        if bar_millis <= 0:
            raise ValueError(f"bar_millis must be positive: {bar_millis}")

        def _bars(hours: int) -> int:
            dur_ms = hours * 3_600_000
            return max(1, (dur_ms + bar_millis - 1) // bar_millis)

        return cls(
            momentum_lookback=_bars(12),
            reversal_lookback=_bars(1),
            volume_lookback=_bars(24),
            amihud_lookback=_bars(24),
            residual_momentum_lookback=_bars(12),
            beta_window=_bars(48),
        )


@dataclass(frozen=True, slots=True)
class ContinuousFactorVector:
    """5 point-in-time continuous features for research forecasting."""

    risk_adjusted_momentum: float = 0.0
    short_reversal: float = 0.0
    volume_z_score: float = 0.0
    amihud_illiquidity: float = 0.0
    residual_momentum: float = 0.0

    @classmethod
    def neutral(cls) -> ContinuousFactorVector:
        return cls()

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (
            self.risk_adjusted_momentum,
            self.short_reversal,
            self.volume_z_score,
            self.amihud_illiquidity,
            self.residual_momentum,
        )


class ContinuousFactorSignals:
    """Single-point pure functions for all 5 continuous factors."""

    @staticmethod
    def risk_adjusted_momentum(closes: Sequence[float] | None, end_exclusive: int, lookback: int) -> float:
        n = len(closes) if closes is not None else 0
        end = min(n, end_exclusive)
        if closes is None or lookback <= 0 or end <= lookback:
            return 0.0
        momentum = FactorMath.log_return(closes[end - 1], closes[end - 1 - lookback])
        returns = [FactorMath.log_return(closes[i], closes[i - 1]) for i in range(end - lookback, end)]
        vol = FactorMath.volatility(returns)
        return 0.0 if vol == 0.0 else momentum / vol

    @staticmethod
    def short_reversal(closes: Sequence[float] | None, end_exclusive: int, lookback: int) -> float:
        return -ContinuousFactorSignals.risk_adjusted_momentum(closes, end_exclusive, lookback)

    @staticmethod
    def volume_z_score(volumes: Sequence[float] | None, end_exclusive: int, lookback: int) -> float:
        n = len(volumes) if volumes is not None else 0
        end = min(n, end_exclusive)
        if volumes is None or lookback <= 0 or end == 0:
            return 0.0
        start = max(0, end - lookback)
        return FactorMath.z_score(volumes[end - 1], volumes[start:end])

    @staticmethod
    def amihud_illiquidity(
        closes: Sequence[float] | None,
        volumes: Sequence[float] | None,
        end_exclusive: int,
        lookback: int,
    ) -> float:
        if closes is None or volumes is None:
            return 0.0
        end = min(len(closes), len(volumes), end_exclusive)
        if lookback <= 0 or end < 2:
            return 0.0
        start = max(1, end - lookback)
        total = 0.0
        count = 0
        for i in range(start, end):
            dollar_vol = closes[i] * volumes[i]
            if dollar_vol <= 0.0:
                continue
            total += abs(FactorMath.log_return(closes[i], closes[i - 1])) / dollar_vol
            count += 1
        return 0.0 if count == 0 else total / count

    @staticmethod
    def residual_momentum(
        asset_returns: Sequence[float] | None,
        benchmark_returns: Sequence[float] | None,
        end_exclusive: int,
        lookback: int,
        beta_window: int,
    ) -> float:
        if asset_returns is None or benchmark_returns is None:
            return 0.0
        end = min(len(asset_returns), len(benchmark_returns), end_exclusive)
        if lookback <= 0 or end <= 0:
            return 0.0
        start = max(0, end - lookback)
        total = 0.0
        for i in range(start, end):
            total += RollingRegression.residual_at(asset_returns, benchmark_returns, i, beta_window)
        return total


class ContinuousFactorBuilder:
    """Single-point and O(N) prefix-sum series builder for `ContinuousFactorVector`."""

    @staticmethod
    def build(
        closes: Sequence[float],
        volumes: Sequence[float],
        asset_returns: Sequence[float],
        benchmark_returns: Sequence[float],
        end_exclusive: int,
        params: ContinuousFactorParams,
    ) -> ContinuousFactorVector:
        return ContinuousFactorVector(
            risk_adjusted_momentum=ContinuousFactorSignals.risk_adjusted_momentum(
                closes, end_exclusive, params.momentum_lookback
            ),
            short_reversal=ContinuousFactorSignals.short_reversal(
                closes, end_exclusive, params.reversal_lookback
            ),
            volume_z_score=ContinuousFactorSignals.volume_z_score(
                volumes, end_exclusive, params.volume_lookback
            ),
            amihud_illiquidity=ContinuousFactorSignals.amihud_illiquidity(
                closes, volumes, end_exclusive, params.amihud_lookback
            ),
            residual_momentum=ContinuousFactorSignals.residual_momentum(
                asset_returns,
                benchmark_returns,
                end_exclusive,
                params.residual_momentum_lookback,
                params.beta_window,
            ),
        )

    @staticmethod
    def build_series(
        closes: Sequence[float] | None,
        volumes: Sequence[float] | None,
        asset_returns: Sequence[float] | None,
        benchmark_returns: Sequence[float] | None,
        params: ContinuousFactorParams,
    ) -> list[ContinuousFactorVector]:
        n = len(closes) if closes is not None else 0
        if n == 0 or closes is None:
            return [ContinuousFactorVector.neutral()]
        vols = volumes if volumes is not None else []
        a_rets = asset_returns if asset_returns is not None else []
        b_rets = benchmark_returns if benchmark_returns is not None else []

        close_returns = [0.0] * n
        for i in range(1, n):
            close_returns[i] = FactorMath.log_return(closes[i], closes[i - 1])

        ret_pref, ret_sq_pref = ContinuousFactorBuilder._prefixes(close_returns)
        vol_pref, vol_sq_pref = ContinuousFactorBuilder._prefixes(vols)
        ami_sum, ami_cnt = ContinuousFactorBuilder._amihud_prefix(closes, vols)
        has_benchmark = len(b_rets) > 0

        out: list[ContinuousFactorVector] = []
        for end in range(n + 1):
            ram = ContinuousFactorBuilder._ram_prefix(closes, ret_pref, ret_sq_pref, end, params.momentum_lookback)
            rev = -ContinuousFactorBuilder._ram_prefix(closes, ret_pref, ret_sq_pref, end, params.reversal_lookback)
            vol_z = ContinuousFactorBuilder._z_prefix(vols, vol_pref, vol_sq_pref, end, params.volume_lookback)
            ami = ContinuousFactorBuilder._amihud_mean(ami_sum, ami_cnt, end, params.amihud_lookback)
            res = (
                ContinuousFactorSignals.residual_momentum(
                    a_rets, b_rets, end, params.residual_momentum_lookback, params.beta_window
                )
                if has_benchmark
                else 0.0
            )
            out.append(ContinuousFactorVector(ram, rev, vol_z, ami, res))
        return out

    @staticmethod
    def _prefixes(values: Sequence[float]) -> tuple[list[float], list[float]]:
        n = len(values)
        pref = [0.0] * (n + 1)
        sq_pref = [0.0] * (n + 1)
        for i in range(n):
            v = values[i] if math.isfinite(values[i]) else 0.0
            pref[i + 1] = pref[i] + v
            sq_pref[i + 1] = sq_pref[i] + v * v
        return pref, sq_pref

    @staticmethod
    def _sample_std_prefix(pref: Sequence[float], sq_pref: Sequence[float], start: int, end: int) -> float:
        count = end - start
        if count < 2:
            return 0.0
        s = pref[end] - pref[start]
        ss = sq_pref[end] - sq_pref[start]
        var = (ss - (s * s) / count) / (count - 1)
        return 0.0 if var <= 0.0 else math.sqrt(var)

    @staticmethod
    def _ram_prefix(
        closes: Sequence[float],
        ret_pref: Sequence[float],
        ret_sq_pref: Sequence[float],
        end_exclusive: int,
        lookback: int,
    ) -> float:
        end = min(len(closes), end_exclusive)
        if lookback <= 0 or end <= lookback:
            return 0.0
        mom = FactorMath.log_return(closes[end - 1], closes[end - 1 - lookback])
        vol = ContinuousFactorBuilder._sample_std_prefix(ret_pref, ret_sq_pref, end - lookback, end)
        return 0.0 if vol == 0.0 else mom / vol

    @staticmethod
    def _z_prefix(
        values: Sequence[float],
        pref: Sequence[float],
        sq_pref: Sequence[float],
        end_exclusive: int,
        lookback: int,
    ) -> float:
        end = min(len(values), end_exclusive)
        if lookback <= 0 or end == 0:
            return 0.0
        start = max(0, end - lookback)
        sd = ContinuousFactorBuilder._sample_std_prefix(pref, sq_pref, start, end)
        if sd == 0.0:
            return 0.0
        mean = (pref[end] - pref[start]) / (end - start)
        return (values[end - 1] - mean) / sd

    @staticmethod
    def _amihud_prefix(closes: Sequence[float], volumes: Sequence[float]) -> tuple[list[float], list[int]]:
        n = min(len(closes), len(volumes))
        s = [0.0] * (n + 1)
        c = [0] * (n + 1)
        for i in range(1, n):
            s[i + 1] = s[i]
            c[i + 1] = c[i]
            dv = closes[i] * volumes[i]
            if dv > 0.0:
                s[i + 1] += abs(FactorMath.log_return(closes[i], closes[i - 1])) / dv
                c[i + 1] += 1
        return s, c

    @staticmethod
    def _amihud_mean(ami_sum: Sequence[float], ami_cnt: Sequence[int], end_exclusive: int, lookback: int) -> float:
        end = min(len(ami_sum) - 1, end_exclusive)
        if lookback <= 0 or end < 2:
            return 0.0
        start = max(1, end - lookback)
        cnt = ami_cnt[end] - ami_cnt[start]
        return 0.0 if cnt == 0 else (ami_sum[end] - ami_sum[start]) / cnt


# ==================== Garman-Klass Range Variance & Volatility ====================


class RangeVariance:
    """OHLC range variance estimator (Garman-Klass only, matching upstream)."""

    @staticmethod
    def garman_klass(open_px: float, high_px: float, low_px: float, close_px: float) -> float:
        """0.5 * (ln(H/L))^2 - (2*ln(2) - 1) * (ln(C/O))^2."""
        if open_px <= 0.0 or high_px <= 0.0 or low_px <= 0.0 or close_px <= 0.0:
            return 0.0
        ln_hl = math.log(high_px / low_px)
        ln_co = math.log(close_px / open_px)
        return 0.5 * ln_hl * ln_hl - _TWO_LN2_MINUS_1 * ln_co * ln_co


class RealizedVarianceSeries:
    """Per-bar variance and post-decision horizon integrated variance sums."""

    @staticmethod
    def per_bar_close_variance(series: Sequence[KlineBar]) -> list[float]:
        n = len(series)
        out = [0.0] * n
        if n < 2:
            return out
        prev = float(series[0].close)
        for i in range(1, n):
            c = float(series[i].close)
            r = FactorMath.log_return(c, prev)
            out[i] = r * r
            prev = c
        return out

    @staticmethod
    def per_bar_garman_klass(series: Sequence[KlineBar]) -> list[float]:
        return [
            RangeVariance.garman_klass(float(b.open), float(b.high), float(b.low), float(b.close))
            for b in series
        ]

    @staticmethod
    def horizon_sums(
        per_bar_variance: Sequence[float],
        decision_idx: Sequence[int],
        horizon_bars: int,
    ) -> list[float]:
        """Prefix-sum `sum_{j = idx + 1 .. idx + horizon_bars} per_bar_variance[j]`."""
        n = len(per_bar_variance)
        prefix = [0.0] * (n + 1)
        for i in range(n):
            prefix[i + 1] = prefix[i] + per_bar_variance[i]
        out: list[float] = []
        for idx in decision_idx:
            start = min(idx + 1, n)
            end = min(idx + horizon_bars + 1, n)
            out.append(prefix[end] - prefix[start])
        return out


class VolatilityEstimator:
    """EWMA per-bar volatility (RiskMetrics lambda=0.94) and horizon realized volatility."""

    @staticmethod
    def ewma_volatility(bars: Sequence[KlineBar] | None, lam: float = 0.94) -> float:
        if not bars or len(bars) < 2:
            return 0.0
        var = 0.0
        seeded = False
        prev_close = float(bars[0].close)
        for i in range(1, len(bars)):
            c = float(bars[i].close)
            r = FactorMath.log_return(c, prev_close)
            prev_close = c
            if not seeded:
                var = r * r
                seeded = True
            else:
                var = lam * var + (1.0 - lam) * r * r
        return math.sqrt(var)

    @staticmethod
    def ewma_volatility_from_returns(
        returns: Sequence[float] | None,
        end_exclusive: int,
        lookback_bars: int,
        lam: float = 0.94,
    ) -> float:
        if returns is None or end_exclusive < 2 or lookback_bars < 2:
            return 0.0
        end = min(end_exclusive, len(returns))
        start = max(1, end - lookback_bars + 1)
        if start >= end:
            return 0.0
        var = 0.0
        seeded = False
        for i in range(start, end):
            r = returns[i]
            if not math.isfinite(r):
                r = 0.0
            if not seeded:
                var = r * r
                seeded = True
            else:
                var = lam * var + (1.0 - lam) * r * r
        return math.sqrt(var)

    @staticmethod
    def realized_volatility(bars: Sequence[KlineBar] | None) -> float:
        if not bars or len(bars) < 2:
            return 0.0
        sum_sq = 0.0
        prev_close = float(bars[0].close)
        for i in range(1, len(bars)):
            c = float(bars[i].close)
            r = FactorMath.log_return(c, prev_close)
            prev_close = c
            sum_sq += r * r
        return math.sqrt(sum_sq)
