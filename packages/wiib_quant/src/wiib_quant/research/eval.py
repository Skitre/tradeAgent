"""Triple-barrier & regime labeling, Patton QLIKE/MSE, Newey-West DM test, and walk-forward evaluation."""

from __future__ import annotations

import logging
import math
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal, localcontext
from enum import IntEnum
from pathlib import Path
from typing import ClassVar

from wiib_common.market import KlineBar
from wiib_common.schemas import CamelModel
from wiib_quant.research.factors import (
    ContinuousFactorBuilder,
    ContinuousFactorParams,
    FactorMath,
    ForecastHorizon,
    RealizedVarianceSeries,
    VolatilityEstimator,
)
from wiib_quant.research.forecast import (
    EwmaVolForecaster,
    Forecaster,
    HarRvVolForecaster,
    HorizonScaledVolForecaster,
    IndicatorAdapter,
    MarketRegime,
    MultiOutputForecaster,
    ResearchFeatures,
    TrainingSample,
    VolatilityRiskContext,
    VolatilityRiskSummary,
)
from wiib_quant.strategy.core import DEFAULT_INTERVAL, KlineAggregator
from wiib_quant.strategy.protocols import KlineHistoryStoreProtocol, maybe_await

logger = logging.getLogger(__name__)

_Q10 = Decimal("0.0000000001")
_Q0 = Decimal("1")


# ==================== Labels ====================


class BarrierLabel(IntEnum):
    UPPER = 1
    LOWER = -1
    VERTICAL = 0


class TripleBarrierLabeler:
    """Triple-barrier ground-truth labeler (`entry * (1 +/- k * sigma)`)."""

    @staticmethod
    def label(
        entry_price: Decimal,
        k: float,
        sigma: float,
        path_bars: Sequence[KlineBar] | None,
    ) -> BarrierLabel:
        if not path_bars:
            return BarrierLabel.VERTICAL
        upper = entry_price * Decimal(str(1.0 + k * sigma))
        lower = entry_price * Decimal(str(1.0 - k * sigma))
        for b in path_bars:
            up_hit = b.high >= upper
            low_hit = b.low <= lower
            if up_hit and low_hit:
                return BarrierLabel.UPPER if b.close >= entry_price else BarrierLabel.LOWER
            if up_hit:
                return BarrierLabel.UPPER
            if low_hit:
                return BarrierLabel.LOWER
        return BarrierLabel.VERTICAL


class RegimeLabeler:
    """Ground-truth future path regime labeler (`SHOCK` priority > `dir >= 1.25` trend > `RANGING`)."""

    DEFAULT_DIRECTIONALITY_THRESHOLD: float = 1.25
    DEFAULT_SHOCK_VOL_MULTIPLE: float = 3.0

    @classmethod
    def label(
        cls,
        future_path: Sequence[KlineBar] | None,
        baseline_sigma: float,
        directionality_threshold: float = DEFAULT_DIRECTIONALITY_THRESHOLD,
        shock_vol_multiple: float = DEFAULT_SHOCK_VOL_MULTIPLE,
    ) -> MarketRegime:
        if not future_path or len(future_path) < 2:
            return MarketRegime.RANGING
        realized_vol = VolatilityEstimator.realized_volatility(future_path)
        if baseline_sigma > 0.0 and realized_vol > shock_vol_multiple * baseline_sigma:
            return MarketRegime.SHOCK
        if realized_vol <= 0.0:
            return MarketRegime.RANGING
        first_c = float(future_path[0].close)
        last_c = float(future_path[-1].close)
        net_ret = FactorMath.log_return(last_c, first_c)
        directionality = abs(net_ret) / realized_vol
        if directionality >= directionality_threshold:
            return MarketRegime.TRENDING_UP if net_ret >= 0.0 else MarketRegime.TRENDING_DOWN
        return MarketRegime.RANGING


# ==================== Statistical Metrics ====================


class NormalDistribution:
    """Standard normal CDF via Abramowitz-Stegun 7.1.26 erf approximation (`|err| <= 1.5e-7`)."""

    _SQRT2: float = math.sqrt(2.0)

    @classmethod
    def cdf(cls, x: float) -> float:
        return 0.5 * (1.0 + cls._erf(x / cls._SQRT2))

    @staticmethod
    def _erf(x: float) -> float:
        if x == 0.0:
            return 0.0
        t = 1.0 / (1.0 + 0.3275911 * abs(x))
        poly = (
            (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
            + 0.254829592
        ) * t
        y = 1.0 - poly * math.exp(-x * x)
        return y if x > 0.0 else -y


class ReturnSeries(CamelModel):
    name: str
    period_returns: list[Decimal]
    periods_per_year: int


class RiskAdjustedMetrics(CamelModel):
    """Annualized Sharpe, Calmar, MaxDD, CAGR, hit rate, and period count."""

    annualized_sharpe: float
    calmar: float
    max_drawdown: float
    cagr: float
    hit_rate: float
    periods: int

    @classmethod
    def from_series(cls, series: ReturnSeries) -> RiskAdjustedMetrics:
        rs = series.period_returns
        n = len(rs)
        if n == 0:
            return cls(
                annualized_sharpe=0.0,
                calmar=0.0,
                max_drawdown=0.0,
                cagr=0.0,
                hit_rate=0.0,
                periods=0,
            )
        r = [float(x) for x in rs]
        mean = sum(r) / n
        var = (sum((x - mean) ** 2 for x in r) / (n - 1)) if n > 1 else 0.0
        sd = math.sqrt(var)
        sharpe = 0.0 if sd == 0.0 else (mean / sd) * math.sqrt(series.periods_per_year)

        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        wins = 0
        for x in r:
            equity *= 1.0 + x
            if equity > peak:
                peak = equity
            dd = 0.0 if peak == 0.0 else (peak - equity) / peak
            if dd > max_dd:
                max_dd = dd
            if x > 0.0:
                wins += 1

        years = n / series.periods_per_year
        cagr = (math.pow(max(equity, 0.0), 1.0 / years) - 1.0) if (years > 0.0 and equity > 0.0) else (-1.0 if equity <= 0.0 else 0.0)
        calmar = 0.0 if max_dd == 0.0 else cagr / max_dd
        hit_rate = wins / n
        return cls(
            annualized_sharpe=sharpe,
            calmar=calmar,
            max_drawdown=max_dd,
            cagr=cagr,
            hit_rate=hit_rate,
            periods=n,
        )


class VolForecastScore(CamelModel):
    """Patton (2011) variance MSE & QLIKE losses with `VARIANCE_FLOOR = 1e-12`."""

    mse: float
    qlike: float
    n: int

    VARIANCE_FLOOR: ClassVar[float] = 1e-12

    @classmethod
    def evaluate(cls, predicted_sigma: Sequence[float], realized_return: Sequence[float]) -> VolForecastScore:
        cls._validate(predicted_sigma, realized_return)
        n = len(predicted_sigma)
        if n == 0:
            return cls(mse=0.0, qlike=0.0, n=0)
        sum_mse = 0.0
        sum_qlike = 0.0
        for p, r in zip(predicted_sigma, realized_return, strict=True):
            h = max(p * p, cls.VARIANCE_FLOOR)
            x = max(r * r, cls.VARIANCE_FLOOR)
            sum_mse += (h - x) * (h - x)
            sum_qlike += x / h - math.log(x / h) - 1.0
        return cls(mse=sum_mse / n, qlike=sum_qlike / n, n=n)

    @classmethod
    def qlike_losses(cls, predicted_sigma: Sequence[float], realized_return: Sequence[float]) -> list[float]:
        cls._validate(predicted_sigma, realized_return)
        out: list[float] = []
        for p, r in zip(predicted_sigma, realized_return, strict=True):
            h = max(p * p, cls.VARIANCE_FLOOR)
            x = max(r * r, cls.VARIANCE_FLOOR)
            out.append(x / h - math.log(x / h) - 1.0)
        return out

    @staticmethod
    def _validate(predicted_sigma: Sequence[float], realized_return: Sequence[float]) -> None:
        if len(predicted_sigma) != len(realized_return):
            raise ValueError(
                f"predicted_sigma and realized_return length mismatch: {len(predicted_sigma)} vs {len(realized_return)}"
            )


class ForecastAccuracyComparison(CamelModel):
    """One-sided Newey-West Bartlett-kernel Diebold-Mariano loss comparison (`diff = baseline - model`)."""

    mean_loss_diff: float
    dm_statistic: float
    p_value: float
    n: int
    max_lag: int

    def model_better_at(self, alpha: float) -> bool:
        return self.mean_loss_diff > 0.0 and self.p_value <= alpha

    @classmethod
    def compare_losses(
        cls,
        model_losses: Sequence[float],
        baseline_losses: Sequence[float],
        max_lag: int,
    ) -> ForecastAccuracyComparison:
        if len(model_losses) != len(baseline_losses):
            raise ValueError(
                f"loss sequence length mismatch: {len(model_losses)} vs {len(baseline_losses)}"
            )
        n = len(model_losses)
        if n == 0:
            return cls(mean_loss_diff=0.0, dm_statistic=0.0, p_value=1.0, n=0, max_lag=0)

        diff = [b - m for m, b in zip(model_losses, baseline_losses, strict=True)]
        mean = sum(diff) / n
        lag = max(0, min(max_lag, n - 1))
        lrv = cls._long_run_variance(diff, mean, lag)
        if lrv <= 0.0:
            if mean > 0.0:
                return cls(mean_loss_diff=mean, dm_statistic=float("inf"), p_value=0.0, n=n, max_lag=lag)
            if mean < 0.0:
                return cls(mean_loss_diff=mean, dm_statistic=float("-inf"), p_value=1.0, n=n, max_lag=lag)
            return cls(mean_loss_diff=0.0, dm_statistic=0.0, p_value=1.0, n=n, max_lag=lag)

        stat = mean / math.sqrt(lrv / n)
        p_val = 1.0 - NormalDistribution.cdf(stat)
        return cls(mean_loss_diff=mean, dm_statistic=stat, p_value=p_val, n=n, max_lag=lag)

    @classmethod
    def _long_run_variance(cls, diff: Sequence[float], mean: float, max_lag: int) -> float:
        out = cls._autocovariance(diff, mean, 0)
        for lag in range(1, max_lag + 1):
            weight = 1.0 - lag / (max_lag + 1)
            out += 2.0 * weight * cls._autocovariance(diff, mean, lag)
        return max(0.0, out)

    @staticmethod
    def _autocovariance(diff: Sequence[float], mean: float, lag: int) -> float:
        n = len(diff)
        total = 0.0
        for i in range(lag, n):
            total += (diff[i] - mean) * (diff[i - lag] - mean)
        return total / n


class VolCalibrationBucket(CamelModel):
    bucket_index: int
    n: int
    min_predicted_sigma: float
    max_predicted_sigma: float
    mean_predicted_variance: float
    mean_realized_variance: float
    realized_to_predicted_ratio: float


class VolCalibrationReport(CamelModel):
    """Equal-frequency calibration buckets sorted ascending by predicted sigma."""

    n: int
    bucket_count: int
    mean_predicted_variance: float
    mean_realized_variance: float
    realized_to_predicted_ratio: float
    buckets: list[VolCalibrationBucket]

    VARIANCE_FLOOR: ClassVar[float] = 1e-12

    @classmethod
    def evaluate(
        cls,
        predicted_sigma: Sequence[float],
        realized_return: Sequence[float],
        requested_buckets: int = 5,
    ) -> VolCalibrationReport:
        if len(predicted_sigma) != len(realized_return):
            raise ValueError("predicted_sigma and realized_return length mismatch")
        n = len(predicted_sigma)
        if n == 0 or requested_buckets <= 0:
            return cls(
                n=n,
                bucket_count=0,
                mean_predicted_variance=0.0,
                mean_realized_variance=0.0,
                realized_to_predicted_ratio=0.0,
                buckets=[],
            )

        points: list[tuple[float, float, float]] = []
        pred_sum = 0.0
        real_sum = 0.0
        for p, r in zip(predicted_sigma, realized_return, strict=True):
            sigma = max(p, 0.0)
            pv = max(sigma * sigma, cls.VARIANCE_FLOOR)
            rv = max(r * r, cls.VARIANCE_FLOOR)
            points.append((sigma, pv, rv))
            pred_sum += pv
            real_sum += rv
        points.sort(key=lambda pt: pt[0])

        bucket_count = min(requested_buckets, n)
        buckets: list[VolCalibrationBucket] = []
        for b in range(bucket_count):
            start = b * n // bucket_count
            end = (b + 1) * n // bucket_count
            sub = points[start:end]
            bn = len(sub)
            bp = sum(x[1] for x in sub) / bn
            br = sum(x[2] for x in sub) / bn
            buckets.append(
                VolCalibrationBucket(
                    bucket_index=b,
                    n=bn,
                    min_predicted_sigma=sub[0][0],
                    max_predicted_sigma=sub[-1][0],
                    mean_predicted_variance=bp,
                    mean_realized_variance=br,
                    realized_to_predicted_ratio=(br / bp) if bp > 0.0 else 0.0,
                )
            )

        mean_pred = pred_sum / n
        mean_real = real_sum / n
        return cls(
            n=n,
            bucket_count=bucket_count,
            mean_predicted_variance=mean_pred,
            mean_realized_variance=mean_real,
            realized_to_predicted_ratio=(mean_real / mean_pred) if mean_pred > 0.0 else 0.0,
            buckets=buckets,
        )


_REGIME_ORDER: tuple[MarketRegime, ...] = (
    MarketRegime.TRENDING_UP,
    MarketRegime.TRENDING_DOWN,
    MarketRegime.RANGING,
    MarketRegime.SHOCK,
)
_REGIME_IDX: dict[MarketRegime, int] = {r: idx for idx, r in enumerate(_REGIME_ORDER)}


class RegimeClassificationScore(CamelModel):
    """4-class regime classification metrics with complete 4x4 confusion matrix."""

    accuracy: float
    naive_accuracy: float
    beats_naive: bool
    balanced_accuracy: float
    macro_f1: float
    n: int
    confusion_matrix: dict[str, dict[str, int]]

    def balanced_chance_level(self) -> float:
        present = sum(1 for row in self.confusion_matrix.values() if sum(row.values()) > 0)
        return 0.0 if present <= 0 else 1.0 / present

    def beats_balanced_chance(self) -> bool:
        return self.n > 0 and self.balanced_accuracy > self.balanced_chance_level()

    @classmethod
    def evaluate(
        cls,
        predicted: Sequence[MarketRegime],
        actual: Sequence[MarketRegime],
        naive_predicted: Sequence[MarketRegime | None] | None = None,
    ) -> RegimeClassificationScore:
        if len(predicted) != len(actual):
            raise ValueError(f"predicted and actual length mismatch: {len(predicted)} vs {len(actual)}")
        n = len(predicted)
        if naive_predicted is None:
            naive_seq: list[MarketRegime | None] = [None] + list(actual[:-1]) if n > 0 else []
        else:
            if len(naive_predicted) != n:
                raise ValueError(f"naive_predicted and actual length mismatch: {len(naive_predicted)} vs {n}")
            naive_seq = list(naive_predicted)

        empty_cm = {a.value: {p.value: 0 for p in _REGIME_ORDER} for a in _REGIME_ORDER}
        if n == 0:
            return cls(
                accuracy=0.0,
                naive_accuracy=0.0,
                beats_naive=False,
                balanced_accuracy=0.0,
                macro_f1=0.0,
                n=0,
                confusion_matrix=empty_cm,
            )

        cm = [[0] * 4 for _ in range(4)]
        for p, a in zip(predicted, actual, strict=True):
            cm[_REGIME_IDX[a]][_REGIME_IDX[p]] += 1

        correct = sum(cm[c][c] for c in range(4))
        accuracy = correct / n

        naive_n = 0
        naive_correct = 0
        for npred, a in zip(naive_seq, actual, strict=True):
            if npred is None:
                continue
            naive_n += 1
            if npred == a:
                naive_correct += 1
        naive_acc = (naive_correct / naive_n) if naive_n > 0 else 0.0

        rec_sum = 0.0
        f1_sum = 0.0
        present = 0
        for c in range(4):
            row_sum = sum(cm[c])
            if row_sum == 0:
                continue
            col_sum = sum(cm[a][c] for a in range(4))
            recall = cm[c][c] / row_sum
            precision = (cm[c][c] / col_sum) if col_sum > 0 else 0.0
            f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
            rec_sum += recall
            f1_sum += f1
            present += 1

        bal_acc = (rec_sum / present) if present > 0 else 0.0
        macro_f1 = (f1_sum / present) if present > 0 else 0.0

        cm_map = {
            _REGIME_ORDER[a].value: {_REGIME_ORDER[p].value: cm[a][p] for p in range(4)}
            for a in range(4)
        }
        return cls(
            accuracy=accuracy,
            naive_accuracy=naive_acc,
            beats_naive=accuracy > naive_acc,
            balanced_accuracy=bal_acc,
            macro_f1=macro_f1,
            n=n,
            confusion_matrix=cm_map,
        )


# ==================== Benchmarks & Walk-Forward Splits ====================


class BenchmarkCalculator:
    """Buy-and-hold benchmark and Aronson seeded Fisher-Yates permutation test."""

    @staticmethod
    def buy_and_hold_return(bars: Sequence[KlineBar] | None) -> Decimal:
        if not bars or len(bars) < 2:
            return Decimal("0")
        first = bars[0].close
        last = bars[-1].close
        if first == 0:
            return Decimal("0")
        return ((last - first) / first).quantize(_Q10, rounding=ROUND_HALF_UP)

    @staticmethod
    def permutation_percentile(
        positions: Sequence[int],
        period_returns: Sequence[Decimal],
        iterations: int,
        seed: int,
    ) -> float:
        n = len(positions)
        if n == 0 or iterations <= 0:
            return 0.0
        rr = [float(x) for x in period_returns]
        base_pos = list(positions)
        real_ret = sum(p * r for p, r in zip(base_pos, rr, strict=True))
        rng = random.Random(seed)
        less_count = 0
        for _ in range(iterations):
            p = list(base_pos)
            for i in range(n - 1, 0, -1):
                j = rng.randrange(i + 1)
                p[i], p[j] = p[j], p[i]
            ret = sum(pi * ri for pi, ri in zip(p, rr, strict=True))
            if ret < real_ret:
                less_count += 1
        return less_count / iterations


@dataclass(frozen=True, slots=True)
class WalkForwardWindow:
    train_start: int
    train_end: int
    test_start: int
    test_end: int

    @property
    def test_size(self) -> int:
        return self.test_end - self.test_start


class WalkForwardEvaluator:
    """Expanding purged + embargoed walk-forward window splitter."""

    @staticmethod
    def windows(
        total: int,
        test_size: int,
        horizon_bars: int,
        embargo: int,
        min_train: int,
    ) -> list[WalkForwardWindow]:
        out: list[WalkForwardWindow] = []
        if test_size <= 0 or total <= 0:
            return out
        gap = horizon_bars + embargo
        test_start = min_train + gap
        while test_start + test_size <= total:
            train_end = test_start - gap
            if train_end >= min_train:
                out.append(WalkForwardWindow(0, train_end, test_start, test_start + test_size))
            test_start += test_size
        return out


# ==================== Evaluation Params, Simulators & Reports ====================


@dataclass(frozen=True, slots=True)
class EvalParams:
    k: float = 1.5
    lam: float = 0.94
    test_size: int = 576
    embargo_bars: int = 12
    min_train: int = 2016
    iterations: int = 1000
    naive_percentile_threshold: float = 0.95
    seed: int = 42
    cost_bps: float = 0.0

    def __post_init__(self) -> None:
        if self.cost_bps < 0.0 or not math.isfinite(self.cost_bps):
            raise ValueError(f"cost_bps must be finite non-negative: {self.cost_bps}")

    @classmethod
    def defaults(cls) -> EvalParams:
        return cls()

    def cost_rate(self) -> Decimal:
        return Decimal(str(self.cost_bps)) / Decimal("10000")


@dataclass(frozen=True, slots=True)
class HorizonPathOutcome:
    actual_change_bps: int
    max_up_bps: int
    max_down_bps: int

    def directional_change_bps(self, direction: int) -> int:
        return self.actual_change_bps if direction > 0 else (-self.actual_change_bps if direction < 0 else 0)

    def max_favorable_bps(self, direction: int) -> int:
        return self.max_up_bps if direction > 0 else (self.max_down_bps if direction < 0 else 0)

    def max_adverse_bps(self, direction: int) -> int:
        return self.max_down_bps if direction > 0 else (self.max_up_bps if direction < 0 else 0)

    @classmethod
    def from_stats(
        cls,
        entry: Decimal | None,
        close: Decimal | None,
        high: Decimal | None,
        low: Decimal | None,
    ) -> HorizonPathOutcome:
        if entry is None or entry <= 0:
            return cls(0, 0, 0)
        safe_close = close if close is not None else entry
        safe_high = high if high is not None else safe_close
        safe_low = low if low is not None else safe_close
        return cls(
            cls._bps(entry, safe_close),
            max(0, cls._bps(entry, safe_high)),
            max(0, -cls._bps(entry, safe_low)),
        )

    @staticmethod
    def _bps(src: Decimal, dst: Decimal) -> int:
        if src == 0:
            return 0
        return int(((dst - src) * Decimal("10000") / src).quantize(_Q0, rounding=ROUND_HALF_UP))


class DirectionPathSummary(CamelModel):
    traded_points: int
    avg_directional_change_bps: float
    avg_max_favorable_bps: float
    avg_max_adverse_bps: float

    @classmethod
    def from_outcomes(
        cls,
        directions: Sequence[int],
        outcomes: Sequence[HorizonPathOutcome],
    ) -> DirectionPathSummary:
        if len(directions) != len(outcomes):
            raise ValueError("directions and outcomes length mismatch")
        n = 0
        directional = 0.0
        favorable = 0.0
        adverse = 0.0
        for raw_d, outcome in zip(directions, outcomes, strict=True):
            d = 1 if raw_d > 0 else (-1 if raw_d < 0 else 0)
            if d == 0:
                continue
            directional += outcome.directional_change_bps(d)
            favorable += outcome.max_favorable_bps(d)
            adverse += outcome.max_adverse_bps(d)
            n += 1
        if n == 0:
            return cls(
                traded_points=0,
                avg_directional_change_bps=0.0,
                avg_max_favorable_bps=0.0,
                avg_max_adverse_bps=0.0,
            )
        return cls(
            traded_points=n,
            avg_directional_change_bps=directional / n,
            avg_max_favorable_bps=favorable / n,
            avg_max_adverse_bps=adverse / n,
        )


def _compound(returns: Sequence[Decimal]) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 18
        ctx.rounding = ROUND_HALF_UP
        eq = Decimal("1")
        for r in returns:
            eq = eq * (Decimal("1") + r)
        net = (eq - Decimal("1")).quantize(_Q10, rounding=ROUND_HALF_UP)
        return net.normalize() if net != 0 else Decimal("0")


@dataclass(frozen=True, slots=True)
class _DirectionVerdict:
    series: ReturnSeries
    metrics: RiskAdjustedMetrics
    strategy_return: Decimal
    naive_percentile: float
    non_overlap_return: Decimal
    non_overlap_sharpe: float
    non_overlap_periods: int
    non_overlap_hit_rate: float
    non_overlap_active_hit_rate: float
    non_overlap_naive_percentile: float
    exposure: float
    turnover: float


class DirectionLegSimulator:
    """Shared overlapping (diagnostic) & non-overlapping (primary verdict) direction leg simulator."""

    def __init__(self, cost_rate: Decimal, horizon_decision_bars: int) -> None:
        self._cost_rate = cost_rate
        self._has_cost = cost_rate > 0
        self._horizon_decision_bars = horizon_decision_bars

        self.positions: list[int] = []
        self._pos_returns: list[Decimal] = []
        self._test_long_returns: list[Decimal] = []
        self._non_overlap_returns: list[Decimal] = []
        self._non_overlap_positions: list[int] = []
        self._non_overlap_long_returns: list[Decimal] = []
        self._next_non_overlap_bar_idx: int = -(2**62)
        self._non_overlap_hits: int = 0
        self._non_overlap_active: int = 0
        self._non_overlap_active_hits: int = 0
        self._active_count: int = 0
        self._position_changes: int = 0
        self._previous_direction: int = 0
        self._has_previous: bool = False

    def record(self, raw_direction: int, long_return: Decimal, decision_bar_index: int) -> None:
        norm_dir = 1 if raw_direction > 0 else (-1 if raw_direction < 0 else 0)
        self.positions.append(norm_dir)
        self._test_long_returns.append(long_return)
        pos_ret = long_return * Decimal(norm_dir)
        if self._has_cost and norm_dir != 0:
            pos_ret -= self._cost_rate
        self._pos_returns.append(pos_ret)

        if norm_dir != 0:
            self._active_count += 1
        if self._has_previous and norm_dir != self._previous_direction:
            self._position_changes += 1
        self._previous_direction = norm_dir
        self._has_previous = True

        if decision_bar_index >= self._next_non_overlap_bar_idx:
            self._non_overlap_returns.append(pos_ret)
            self._non_overlap_positions.append(norm_dir)
            self._non_overlap_long_returns.append(long_return)
            if pos_ret > 0:
                self._non_overlap_hits += 1
            if norm_dir != 0:
                self._non_overlap_active += 1
                if pos_ret > 0:
                    self._non_overlap_active_hits += 1
            self._next_non_overlap_bar_idx = decision_bar_index + self._horizon_decision_bars

    def summarize(self, name: str, horizon: ForecastHorizon, params: EvalParams) -> _DirectionVerdict:
        total = len(self.positions)
        series = ReturnSeries(name=name, period_returns=list(self._pos_returns), periods_per_year=horizon.periods_per_year)
        metrics = RiskAdjustedMetrics.from_series(series)
        naive_pct = (
            BenchmarkCalculator.permutation_percentile(self.positions, self._test_long_returns, params.iterations, params.seed)
            if self.positions
            else 0.0
        )
        strat_ret = _compound(self._pos_returns)

        if self._non_overlap_returns:
            no_ret = _compound(self._non_overlap_returns)
            no_sharpe = RiskAdjustedMetrics.from_series(
                ReturnSeries(
                    name=f"{name}_non_overlap",
                    period_returns=list(self._non_overlap_returns),
                    periods_per_year=horizon.periods_per_year,
                )
            ).annualized_sharpe
            no_naive = BenchmarkCalculator.permutation_percentile(
                self._non_overlap_positions,
                self._non_overlap_long_returns,
                params.iterations,
                params.seed,
            )
            no_hit = self._non_overlap_hits / len(self._non_overlap_returns)
        else:
            no_ret = Decimal("0")
            no_sharpe = 0.0
            no_naive = 0.0
            no_hit = 0.0

        no_active_hit = (self._non_overlap_active_hits / self._non_overlap_active) if self._non_overlap_active > 0 else 0.0
        exposure = (self._active_count / total) if total > 0 else 0.0
        turnover = (self._position_changes / (total - 1)) if total > 1 else 0.0
        return _DirectionVerdict(
            series=series,
            metrics=metrics,
            strategy_return=strat_ret,
            naive_percentile=naive_pct,
            non_overlap_return=no_ret,
            non_overlap_sharpe=no_sharpe,
            non_overlap_periods=len(self._non_overlap_returns),
            non_overlap_hit_rate=no_hit,
            non_overlap_active_hit_rate=no_active_hit,
            non_overlap_naive_percentile=no_naive,
            exposure=exposure,
            turnover=turnover,
        )


@dataclass(frozen=True, slots=True)
class AssembledPoints:
    decision_interval_bars: list[KlineBar]
    decision_bars: list[KlineBar]
    decision_bar_indexes: list[int]
    horizon_decision_bars: int
    decision_bar_millis: int
    points: int
    features_by_point: list[ResearchFeatures]
    long_barrier_returns_by_point: list[Decimal]
    path_outcomes_by_point: list[HorizonPathOutcome]
    samples_by_point: list[TrainingSample]
    baseline_sigma_by_point: list[float]


class StrategyLine(CamelModel):
    name: str
    metrics: RiskAdjustedMetrics
    strategy_return: Decimal
    beat_buy_and_hold: bool
    naive_percentile: float
    beat_naive: bool
    return_series: ReturnSeries
    non_overlap_return: Decimal
    non_overlap_sharpe: float
    non_overlap_periods: int
    non_overlap_hit_rate: float
    non_overlap_active_hit_rate: float
    beat_buy_and_hold_by_non_overlap: bool
    non_overlap_naive_percentile: float
    beat_non_overlap_naive: bool
    exposure: float
    turnover: float


class ComparisonReport(CamelModel):
    symbol: str
    horizon_hours: int
    decision_bar_minutes: int
    total_decision_bars: int
    test_points: int
    buy_and_hold_return: Decimal
    strategies: list[StrategyLine]

    def to_json(self) -> str:
        return self.to_camel_json()


class MultiOutputReport(CamelModel):
    forecaster_name: str
    symbol: str
    horizon_hours: int
    decision_bar_minutes: int
    total_decision_bars: int
    test_points: int
    direction_metrics: RiskAdjustedMetrics
    direction_return: Decimal
    buy_and_hold_return: Decimal
    direction_beats_buy_hold: bool
    direction_naive_percentile: float
    direction_beats_naive: bool
    direction_non_overlap_return: Decimal
    direction_non_overlap_sharpe: float
    direction_non_overlap_periods: int
    direction_non_overlap_beats_buy_hold: bool
    direction_non_overlap_naive_percentile: float
    direction_non_overlap_beats_naive: bool
    direction_path_summary: DirectionPathSummary
    direction_return_series: ReturnSeries
    vol_score: VolForecastScore
    vol_baselines: dict[str, VolForecastScore]
    best_vol_baseline_name: str
    vol_qlike_vs_best_baseline: ForecastAccuracyComparison
    vol_calibration: VolCalibrationReport
    vol_risk_summary: VolatilityRiskSummary
    vol_beats_all_baselines: bool
    regime_score: RegimeClassificationScore
    actual_regime_counts: dict[str, int]
    predicted_regime_counts: dict[str, int]


class ResearchEvalArtifacts:
    """Output directory resolver matching Java `ResearchEvalArtifacts.runDir()`."""

    @staticmethod
    def run_dir() -> Path:
        base = os.getenv("RESEARCH_EVAL_DIR", "target/research-eval")
        run_id = os.getenv("RESEARCH_EVAL_RUN_ID") or datetime.now(tz=UTC).strftime("%Y%m%d%H%M%S")
        return Path(base) / "runs" / run_id


# ==================== ResearchEvalService ====================


class ResearchEvalService:
    """Out-of-sample walk-forward evaluation service (DB-backed & pure bar-list core)."""

    FEATURE_BAR_MILLIS: int = 5 * 60_000
    FIFTEEN_MINUTE_BAR_MILLIS: int = 15 * 60_000
    FEATURE_LOOKBACK_MILLIS: int = 48 * 3_600_000
    FEATURE_LOOKBACK_BARS: int = 48 * 12  # 576 x 5m
    BENCHMARK_SYMBOL: str = "BTCUSDT"

    def __init__(self, store: KlineHistoryStoreProtocol | None = None, *, write_artifacts: bool = True) -> None:
        self.store = store
        self.write_artifacts = write_artifacts

    async def evaluate(
        self,
        symbol: str,
        horizon: ForecastHorizon,
        from_ms: int,
        to_ms: int,
        forecasters: Sequence[Forecaster],
        params: EvalParams | None = None,
    ) -> ComparisonReport:
        if self.store is None:
            raise RuntimeError("KlineHistoryStore is required for ResearchEvalService.evaluate()")
        effective_params = params or EvalParams.defaults()
        base_bars = await maybe_await(self.store.load(symbol, DEFAULT_INTERVAL, from_ms, to_ms))
        benchmark_bars: list[KlineBar] = (
            []
            if symbol.upper() == self.BENCHMARK_SYMBOL
            else await maybe_await(self.store.load(self.BENCHMARK_SYMBOL, DEFAULT_INTERVAL, from_ms, to_ms))
        )
        report = self.evaluate_bars(symbol, horizon, base_bars, forecasters, effective_params, benchmark_bars)
        if self.write_artifacts:
            self._write_report(report)
        return report

    @classmethod
    def evaluate_bars(
        cls,
        symbol: str,
        horizon: ForecastHorizon,
        base_bars: Sequence[KlineBar],
        forecasters: Sequence[Forecaster],
        params: EvalParams | None = None,
        benchmark_base_bars: Sequence[KlineBar] | None = None,
        *,
        feature_lookback_bars: int = FEATURE_LOOKBACK_BARS,
        decision_bar_millis: int = FEATURE_BAR_MILLIS,
    ) -> ComparisonReport:
        effective_params = params or EvalParams.defaults()
        try:
            assembled = cls.assemble_points(
                horizon,
                base_bars,
                benchmark_base_bars or (),
                effective_params,
                feature_lookback_bars=feature_lookback_bars,
                decision_bar_millis=decision_bar_millis,
            )
            return cls.evaluate_assembled(symbol, horizon, assembled, forecasters, effective_params)
        finally:
            IndicatorAdapter.clear_thread_cache()

    @classmethod
    def evaluate_assembled(
        cls,
        symbol: str,
        horizon: ForecastHorizon,
        assembled: AssembledPoints,
        forecasters: Sequence[Forecaster],
        params: EvalParams,
    ) -> ComparisonReport:
        wins = WalkForwardEvaluator.windows(
            assembled.points,
            params.test_size,
            assembled.horizon_decision_bars,
            params.embargo_bars,
            params.min_train,
        )
        first_idx = -1
        last_exit_idx = -1
        test_point_count = 0
        for w in wins:
            if first_idx < 0:
                first_idx = assembled.decision_bar_indexes[w.test_start]
            last_test_pt = w.test_end - 1
            last_exit_idx = max(
                last_exit_idx,
                assembled.decision_bar_indexes[last_test_pt] + assembled.horizon_decision_bars,
            )
            test_point_count += w.test_size

        if first_idx >= 0 and last_exit_idx < len(assembled.decision_interval_bars):
            buy_hold = BenchmarkCalculator.buy_and_hold_return(
                assembled.decision_interval_bars[first_idx : last_exit_idx + 1]
            )
        else:
            buy_hold = Decimal("0")

        lines: list[StrategyLine] = []
        for fc in forecasters:
            sim = DirectionLegSimulator(params.cost_rate(), assembled.horizon_decision_bars)
            for w in wins:
                trained = fc.fit(assembled.samples_by_point[w.train_start : w.train_end])
                for i in range(w.test_start, w.test_end):
                    direction = trained.forecast(assembled.features_by_point[i]).direction
                    sim.record(direction, assembled.long_barrier_returns_by_point[i], assembled.decision_bar_indexes[i])
            v = sim.summarize(fc.name(), horizon, params)
            lines.append(
                StrategyLine(
                    name=fc.name(),
                    metrics=v.metrics,
                    strategy_return=v.strategy_return,
                    beat_buy_and_hold=v.strategy_return > buy_hold,
                    naive_percentile=v.naive_percentile,
                    beat_naive=v.naive_percentile >= params.naive_percentile_threshold,
                    return_series=v.series,
                    non_overlap_return=v.non_overlap_return,
                    non_overlap_sharpe=v.non_overlap_sharpe,
                    non_overlap_periods=v.non_overlap_periods,
                    non_overlap_hit_rate=v.non_overlap_hit_rate,
                    non_overlap_active_hit_rate=v.non_overlap_active_hit_rate,
                    beat_buy_and_hold_by_non_overlap=v.non_overlap_return > buy_hold,
                    non_overlap_naive_percentile=v.non_overlap_naive_percentile,
                    beat_non_overlap_naive=v.non_overlap_naive_percentile >= params.naive_percentile_threshold,
                    exposure=v.exposure,
                    turnover=v.turnover,
                )
            )

        return ComparisonReport(
            symbol=symbol,
            horizon_hours=horizon.hours,
            decision_bar_minutes=assembled.decision_bar_millis // 60_000,
            total_decision_bars=assembled.points,
            test_points=test_point_count,
            buy_and_hold_return=buy_hold,
            strategies=lines,
        )

    @classmethod
    def assemble_points(
        cls,
        horizon: ForecastHorizon,
        base_bars: Sequence[KlineBar],
        benchmark_base_bars: Sequence[KlineBar],
        params: EvalParams,
        *,
        feature_lookback_bars: int = FEATURE_LOOKBACK_BARS,
        decision_bar_millis: int = FEATURE_BAR_MILLIS,
    ) -> AssembledPoints:
        if decision_bar_millis not in (cls.FEATURE_BAR_MILLIS, cls.FIFTEEN_MINUTE_BAR_MILLIS):
            raise ValueError(f"decision_bar_millis only supports 5m or 15m: {decision_bar_millis}")

        feature_bars = KlineAggregator.aggregate(base_bars, decision_bar_millis)
        bench_feature_bars = KlineAggregator.aggregate(benchmark_base_bars, decision_bar_millis)
        horizon_feature_bars = cls._horizon_decision_bars(horizon, decision_bar_millis)
        decision_indexes = [i for i in range(len(feature_bars)) if i + horizon_feature_bars < len(feature_bars)]
        points = len(decision_indexes)
        decision_bars = [feature_bars[i] for i in decision_indexes]

        closes = [float(b.close) for b in feature_bars]
        volumes = [float(b.volume) for b in feature_bars]
        asset_returns = [0.0] + [FactorMath.log_return(closes[i], closes[i - 1]) for i in range(1, len(closes))] if closes else []
        bench_returns = cls._benchmark_returns(feature_bars, bench_feature_bars)
        cf_params = ContinuousFactorParams.for_bar_millis(decision_bar_millis)
        cf_by_end = ContinuousFactorBuilder.build_series(closes, volumes, asset_returns, bench_returns, cf_params)

        features_by_point: list[ResearchFeatures] = []
        long_barrier_returns: list[Decimal] = []
        path_outcomes: list[HorizonPathOutcome] = []
        samples: list[TrainingSample] = []
        baseline_sigmas: list[float] = []

        path_start = 0
        path_end = 0
        n_base = len(base_bars)

        for feature_idx in decision_indexes:
            d_bar = feature_bars[feature_idx]
            exit_bar = feature_bars[feature_idx + horizon_feature_bars]
            ti = d_bar.close_time
            cf = cf_by_end[feature_idx + 1]
            lookback_from = max(0, feature_idx + 1 - feature_lookback_bars)
            features = ResearchFeatures(feature_bars[lookback_from : feature_idx + 1], cf)
            entry = d_bar.close
            sigma = HorizonScaledVolForecaster.scale(
                VolatilityEstimator.ewma_volatility_from_returns(
                    asset_returns, feature_idx + 1, feature_lookback_bars, params.lam
                ),
                features,
                horizon,
            )
            baseline_sigmas.append(sigma)

            while path_start < n_base and base_bars[path_start].open_time <= ti:
                path_start += 1
            if path_end < path_start:
                path_end = path_start
            path_end_time = ti + horizon.millis
            while path_end < n_base and base_bars[path_end].open_time <= path_end_time:
                path_end += 1

            label, fallback_close, outcome, regime = cls._path_stats(
                base_bars, path_start, path_end, entry, exit_bar.close, params.k, sigma
            )
            long_ret = cls._long_return(entry, fallback_close, label, params.k, sigma)
            fwd_ret = FactorMath.log_return(float(exit_bar.close), float(entry))

            features_by_point.append(features)
            long_barrier_returns.append(long_ret)
            path_outcomes.append(outcome)
            samples.append(TrainingSample(features, long_ret, fwd_ret, regime))

        return AssembledPoints(
            decision_interval_bars=feature_bars,
            decision_bars=decision_bars,
            decision_bar_indexes=decision_indexes,
            horizon_decision_bars=horizon_feature_bars,
            decision_bar_millis=decision_bar_millis,
            points=points,
            features_by_point=features_by_point,
            long_barrier_returns_by_point=long_barrier_returns,
            path_outcomes_by_point=path_outcomes,
            samples_by_point=samples,
            baseline_sigma_by_point=baseline_sigmas,
        )

    @staticmethod
    def _horizon_decision_bars(horizon: ForecastHorizon, decision_bar_millis: int) -> int:
        if horizon.millis <= decision_bar_millis or horizon.millis % decision_bar_millis != 0:
            raise ValueError(f"horizon {horizon} must be a positive multiple of {decision_bar_millis}ms")
        return horizon.millis // decision_bar_millis

    @staticmethod
    def _benchmark_returns(
        asset_bars: Sequence[KlineBar],
        bench_bars: Sequence[KlineBar],
    ) -> list[float]:
        if not asset_bars or not bench_bars:
            return []
        out = [0.0] * len(asset_bars)
        j = 0
        prev_close: float | None = None
        for i, a_bar in enumerate(asset_bars):
            dt = a_bar.close_time
            while j + 1 < len(bench_bars) and bench_bars[j + 1].close_time <= dt:
                j += 1
            if bench_bars[j].close_time > dt:
                continue
            c = float(bench_bars[j].close)
            if prev_close is not None:
                out[i] = FactorMath.log_return(c, prev_close)
            prev_close = c
        return out

    @staticmethod
    def _path_stats(
        bars: Sequence[KlineBar],
        start_inc: int,
        end_exc: int,
        entry: Decimal,
        empty_fallback: Decimal,
        k: float,
        sigma: float,
    ) -> tuple[BarrierLabel, Decimal, HorizonPathOutcome, MarketRegime]:
        close = empty_fallback
        high = empty_fallback
        low = empty_fallback
        label = BarrierLabel.VERTICAL
        if start_inc >= end_exc or entry <= 0:
            return label, close, HorizonPathOutcome.from_stats(entry, close, high, low), MarketRegime.RANGING

        upper = entry * Decimal(str(1.0 + k * sigma)) if sigma > 0.0 else None
        lower = entry * Decimal(str(1.0 - k * sigma)) if sigma > 0.0 else None
        first_c = 0.0
        last_c = 0.0
        prev_c = 0.0
        sum_sq = 0.0
        count = 0

        for i in range(start_inc, end_exc):
            b = bars[i]
            close = b.close
            if count == 0:
                high = b.high
                low = b.low
                first_c = float(close)
            else:
                if b.high > high:
                    high = b.high
                if b.low < low:
                    low = b.low
                c_f = float(close)
                r = FactorMath.log_return(c_f, prev_c)
                sum_sq += r * r
            last_c = float(close)
            prev_c = last_c
            count += 1

            if label == BarrierLabel.VERTICAL and upper is not None and lower is not None:
                up_hit = b.high >= upper
                low_hit = b.low <= lower
                if up_hit and low_hit:
                    label = BarrierLabel.UPPER if b.close >= entry else BarrierLabel.LOWER
                elif up_hit:
                    label = BarrierLabel.UPPER
                elif low_hit:
                    label = BarrierLabel.LOWER

        realized_vol = math.sqrt(sum_sq) if count >= 2 else 0.0
        if sigma > 0.0 and realized_vol > RegimeLabeler.DEFAULT_SHOCK_VOL_MULTIPLE * sigma:
            regime = MarketRegime.SHOCK
        elif realized_vol <= 0.0:
            regime = MarketRegime.RANGING
        else:
            net_ret = FactorMath.log_return(last_c, first_c)
            if abs(net_ret) / realized_vol >= RegimeLabeler.DEFAULT_DIRECTIONALITY_THRESHOLD:
                regime = MarketRegime.TRENDING_UP if net_ret >= 0.0 else MarketRegime.TRENDING_DOWN
            else:
                regime = MarketRegime.RANGING

        return label, close, HorizonPathOutcome.from_stats(entry, close, high, low), regime

    @staticmethod
    def _long_return(
        entry: Decimal,
        fallback_close: Decimal,
        label: BarrierLabel,
        k: float,
        sigma: float,
    ) -> Decimal:
        if entry == 0:
            return Decimal("0")
        if label == BarrierLabel.UPPER:
            return Decimal(str(k * sigma))
        if label == BarrierLabel.LOWER:
            return Decimal(str(-k * sigma))
        return ((fallback_close - entry) / entry).quantize(_Q10, rounding=ROUND_HALF_UP)

    @staticmethod
    def _write_report(report: ComparisonReport) -> None:
        try:
            out_dir = ResearchEvalArtifacts.run_dir()
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{report.symbol}-{report.horizon_hours}h-{int(time.time() * 1000)}.json"
            path.write_text(report.to_json(), encoding="utf-8")
            logger.info("research eval report written: %s", path)
        except Exception as exc:
            logger.warning("failed writing research eval report (ignored): %s", exc)


# ==================== Multi-Output Eval & Vol Truth Proxy Diagnostic ====================


class MultiOutputEvalService:
    """Simultaneous OOS walk-forward evaluation across direction, volatility (GK truth + 4 PIT baselines), and regime."""

    ROLLING_VOL_LOOKBACK_MILLIS: int = 3 * 86_400_000
    VOL_LOSS_DIFF_MIN_LAG: int = 5
    VOL_CALIBRATION_BUCKETS: int = 5
    VOL_SIGNIFICANCE_ALPHA: float = 0.05

    @classmethod
    def evaluate_bars(
        cls,
        symbol: str,
        horizon: ForecastHorizon,
        base_bars: Sequence[KlineBar],
        forecaster: MultiOutputForecaster,
        params: EvalParams | None = None,
        benchmark_bars: Sequence[KlineBar] | None = None,
        *,
        feature_lookback_bars: int = ResearchEvalService.FEATURE_LOOKBACK_BARS,
        decision_bar_millis: int = ResearchEvalService.FEATURE_BAR_MILLIS,
    ) -> MultiOutputReport:
        effective_params = params or EvalParams.defaults()
        try:
            a = ResearchEvalService.assemble_points(
                horizon,
                base_bars,
                benchmark_bars or (),
                effective_params,
                feature_lookback_bars=feature_lookback_bars,
                decision_bar_millis=decision_bar_millis,
            )
            points = a.points
            gk_path_var = RealizedVarianceSeries.horizon_sums(
                RealizedVarianceSeries.per_bar_garman_klass(a.decision_interval_bars),
                a.decision_bar_indexes,
                a.horizon_decision_bars,
            )
            rolling_window = max(1, (cls.ROLLING_VOL_LOOKBACK_MILLIS + a.decision_bar_millis - 1) // a.decision_bar_millis)
            vol_max_lag = max(cls.VOL_LOSS_DIFF_MIN_LAG, a.horizon_decision_bars)

            realized_fwd = [s.realized_forward_return for s in a.samples_by_point]
            sq_prefix = [0.0] * (points + 1)
            for i in range(points):
                sq_prefix[i + 1] = sq_prefix[i] + realized_fwd[i] * realized_fwd[i]

            rw_sigma = [0.0] * points
            prev_ewma = [0.0] * points
            rolling_sig = [0.0] * points
            const_sig = [0.0] * points
            actual_regimes = [s.realized_regime for s in a.samples_by_point]
            known_regimes: list[MarketRegime | None] = [None] * points

            const_sum_sq = 0.0
            const_cnt = 0
            const_acc = 0
            for i in range(points):
                known_end = cls.known_realized_return_end_exclusive(a.decision_bar_indexes, i, a.horizon_decision_bars)
                if known_end > 0:
                    rw_sigma[i] = abs(realized_fwd[known_end - 1])
                while const_acc < known_end:
                    r = realized_fwd[const_acc]
                    const_sum_sq += r * r
                    const_cnt += 1
                    const_acc += 1
                const_sig[i] = math.sqrt(const_sum_sq / const_cnt) if const_cnt > 0 else 0.0
                prev_ewma[i] = a.baseline_sigma_by_point[i - 1] if i >= 1 else 0.0
                r_start = max(0, known_end - rolling_window)
                r_n = known_end - r_start
                rolling_sig[i] = math.sqrt((sq_prefix[known_end] - sq_prefix[r_start]) / r_n) if r_n > 0 else 0.0
                known_regimes[i] = actual_regimes[known_end - 1] if known_end > 0 else None

            wins = WalkForwardEvaluator.windows(
                points,
                effective_params.test_size,
                a.horizon_decision_bars,
                effective_params.embargo_bars,
                effective_params.min_train,
            )

            sim = DirectionLegSimulator(effective_params.cost_rate(), a.horizon_decision_bars)
            path_outcomes: list[HorizonPathOutcome] = []
            pred_sigma: list[float] = []
            realized_for_vol: list[float] = []
            rw_for_vol: list[float] = []
            prev_ewma_for_vol: list[float] = []
            rolling_for_vol: list[float] = []
            const_for_vol: list[float] = []
            vol_contexts: list[VolatilityRiskContext] = []
            pred_regimes: list[MarketRegime] = []
            act_regimes: list[MarketRegime] = []
            naive_regimes: list[MarketRegime | None] = []

            first_idx = -1
            last_exit_idx = -1
            for w in wins:
                if first_idx < 0:
                    first_idx = a.decision_bar_indexes[w.test_start]
                last_exit_idx = max(last_exit_idx, a.decision_bar_indexes[w.test_end - 1] + a.horizon_decision_bars)
                trained = forecaster.fit(a.samples_by_point[w.train_start : w.train_end])
                for i in range(w.test_start, w.test_end):
                    f = trained.forecast(a.features_by_point[i])
                    sim.record(f.direction.direction, a.long_barrier_returns_by_point[i], a.decision_bar_indexes[i])
                    path_outcomes.append(a.path_outcomes_by_point[i])
                    pred_sigma.append(f.expected_volatility)
                    vol_contexts.append(f.volatility_context)
                    realized_for_vol.append(math.sqrt(max(gk_path_var[i], 0.0)))
                    rw_for_vol.append(rw_sigma[i])
                    prev_ewma_for_vol.append(prev_ewma[i])
                    rolling_for_vol.append(rolling_sig[i])
                    const_for_vol.append(const_sig[i])
                    pred_regimes.append(f.regime)
                    act_regimes.append(actual_regimes[i])
                    naive_regimes.append(known_regimes[i])

            dir_v = sim.summarize(forecaster.name(), horizon, effective_params)
            buy_hold = (
                BenchmarkCalculator.buy_and_hold_return(a.decision_interval_bars[first_idx : last_exit_idx + 1])
                if (first_idx >= 0 and last_exit_idx < len(a.decision_interval_bars))
                else Decimal("0")
            )
            dir_path_summary = DirectionPathSummary.from_outcomes(sim.positions, path_outcomes)

            vol_score = VolForecastScore.evaluate(pred_sigma, realized_for_vol)
            baseline_map: dict[str, list[float]] = {
                "randomWalk": rw_for_vol,
                "prevEwma": prev_ewma_for_vol,
                "rolling3d": rolling_for_vol,
                "constant": const_for_vol,
            }
            vol_baselines: dict[str, VolForecastScore] = {}
            best_name = ""
            best_sigma: list[float] = []
            best_qlike = math.inf
            for b_name, b_sig in baseline_map.items():
                sc = VolForecastScore.evaluate(b_sig, realized_for_vol)
                vol_baselines[b_name] = sc
                if sc.qlike < best_qlike:
                    best_qlike = sc.qlike
                    best_name = b_name
                    best_sigma = b_sig

            vol_dm = ForecastAccuracyComparison.compare_losses(
                VolForecastScore.qlike_losses(pred_sigma, realized_for_vol),
                VolForecastScore.qlike_losses(best_sigma, realized_for_vol),
                vol_max_lag,
            )
            vol_beats_all = vol_dm.model_better_at(cls.VOL_SIGNIFICANCE_ALPHA)
            vol_cal = VolCalibrationReport.evaluate(pred_sigma, realized_for_vol, cls.VOL_CALIBRATION_BUCKETS)
            vol_risk = VolatilityRiskSummary.from_contexts(vol_contexts)
            regime_score = RegimeClassificationScore.evaluate(pred_regimes, act_regimes, naive_regimes)

            return MultiOutputReport(
                forecaster_name=forecaster.name(),
                symbol=symbol,
                horizon_hours=horizon.hours,
                decision_bar_minutes=a.decision_bar_millis // 60_000,
                total_decision_bars=points,
                test_points=len(sim.positions),
                direction_metrics=dir_v.metrics,
                direction_return=dir_v.strategy_return,
                buy_and_hold_return=buy_hold,
                direction_beats_buy_hold=dir_v.strategy_return > buy_hold,
                direction_naive_percentile=dir_v.naive_percentile,
                direction_beats_naive=dir_v.naive_percentile >= effective_params.naive_percentile_threshold,
                direction_non_overlap_return=dir_v.non_overlap_return,
                direction_non_overlap_sharpe=dir_v.non_overlap_sharpe,
                direction_non_overlap_periods=dir_v.non_overlap_periods,
                direction_non_overlap_beats_buy_hold=dir_v.non_overlap_return > buy_hold,
                direction_non_overlap_naive_percentile=dir_v.non_overlap_naive_percentile,
                direction_non_overlap_beats_naive=dir_v.non_overlap_naive_percentile
                >= effective_params.naive_percentile_threshold,
                direction_path_summary=dir_path_summary,
                direction_return_series=dir_v.series,
                vol_score=vol_score,
                vol_baselines=vol_baselines,
                best_vol_baseline_name=best_name,
                vol_qlike_vs_best_baseline=vol_dm,
                vol_calibration=vol_cal,
                vol_risk_summary=vol_risk,
                vol_beats_all_baselines=vol_beats_all,
                regime_score=regime_score,
                actual_regime_counts=cls._count_regimes(act_regimes),
                predicted_regime_counts=cls._count_regimes(pred_regimes),
            )
        finally:
            IndicatorAdapter.clear_thread_cache()

    @staticmethod
    def known_realized_return_end_exclusive(
        decision_bar_indexes: Sequence[int],
        point: int,
        horizon_decision_bars: int,
    ) -> int:
        if not decision_bar_indexes or point <= 0 or horizon_decision_bars <= 0:
            return 0
        latest_known = decision_bar_indexes[point] - horizon_decision_bars
        lo = 0
        hi = point
        while lo < hi:
            mid = (lo + hi) // 2
            if decision_bar_indexes[mid] <= latest_known:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @staticmethod
    def _count_regimes(regimes: Sequence[MarketRegime]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in regimes:
            counts[r.value] = counts.get(r.value, 0) + 1
        return counts


class DmRow(CamelModel):
    model: str
    baseline: str
    mean_loss_diff: float
    dm_statistic: float
    p_value: float
    model_better_05: bool


class TruthBlock(CamelModel):
    truth: str
    qlike_by_forecaster: dict[str, float]
    dm: list[DmRow]


class VolTruthProxyReport(CamelModel):
    symbol: str
    horizon_hours: int
    oos_points: int
    truths: list[TruthBlock]


class VolTruthProxyDiagnostic:
    """Side-by-side QLIKE & pairwise DM diagnostic across singleR2, pathRvClose, and pathRvGk."""

    DM_PAIRS: tuple[tuple[str, str], ...] = (
        ("har_gk", "ewma"),
        ("har_gk", "climatology"),
        ("ewma", "climatology"),
        ("har_gk", "lag1_ewma"),
        ("ewma", "lag1_ewma"),
    )

    @classmethod
    def run(
        cls,
        symbol: str,
        horizon: ForecastHorizon,
        base_bars: Sequence[KlineBar],
        params: EvalParams | None = None,
        *,
        feature_lookback_bars: int = ResearchEvalService.FEATURE_LOOKBACK_BARS,
        decision_bar_millis: int = ResearchEvalService.FEATURE_BAR_MILLIS,
    ) -> VolTruthProxyReport:
        effective_params = params or EvalParams.defaults()
        a = ResearchEvalService.assemble_points(
            horizon,
            base_bars,
            (),
            effective_params,
            feature_lookback_bars=feature_lookback_bars,
            decision_bar_millis=decision_bar_millis,
        )
        points = a.points
        realized_fwd = [s.realized_forward_return for s in a.samples_by_point]
        close_rv = RealizedVarianceSeries.horizon_sums(
            RealizedVarianceSeries.per_bar_close_variance(a.decision_interval_bars),
            a.decision_bar_indexes,
            a.horizon_decision_bars,
        )
        gk_rv = RealizedVarianceSeries.horizon_sums(
            RealizedVarianceSeries.per_bar_garman_klass(a.decision_interval_bars),
            a.decision_bar_indexes,
            a.horizon_decision_bars,
        )
        clim = cls._climatology(realized_fwd, a.decision_bar_indexes, a.horizon_decision_bars)
        wins = WalkForwardEvaluator.windows(
            points,
            effective_params.test_size,
            a.horizon_decision_bars,
            effective_params.embargo_bars,
            effective_params.min_train,
        )
        har_gk = HorizonScaledVolForecaster(
            HarRvVolForecaster.gk_defaults(effective_params.lam, decision_bar_millis),
            horizon,
        )
        ewma = HorizonScaledVolForecaster(EwmaVolForecaster(effective_params.lam), horizon)

        sig_har: list[float] = []
        sig_ewma: list[float] = []
        sig_clim: list[float] = []
        sig_lag1: list[float] = []
        t_r2: list[float] = []
        t_close: list[float] = []
        t_gk: list[float] = []

        for w in wins:
            for i in range(w.test_start, w.test_end):
                feat = a.features_by_point[i]
                sig_har.append(har_gk.forecast_sigma(feat))
                sig_ewma.append(ewma.forecast_sigma(feat))
                sig_clim.append(clim[i])
                sig_lag1.append(a.baseline_sigma_by_point[i - 1] if i >= 1 else 0.0)
                t_r2.append(abs(realized_fwd[i]))
                t_close.append(math.sqrt(max(close_rv[i], 0.0)))
                t_gk.append(math.sqrt(max(gk_rv[i], 0.0)))

        sigma_map = {
            "har_gk": sig_har,
            "ewma": sig_ewma,
            "climatology": sig_clim,
            "lag1_ewma": sig_lag1,
        }
        max_lag = max(5, a.horizon_decision_bars)
        truths = [
            cls._truth_block("singleR2", t_r2, sigma_map, max_lag),
            cls._truth_block("pathRvClose", t_close, sigma_map, max_lag),
            cls._truth_block("pathRvGk", t_gk, sigma_map, max_lag),
        ]
        return VolTruthProxyReport(
            symbol=symbol,
            horizon_hours=horizon.hours,
            oos_points=len(sig_har),
            truths=truths,
        )

    @staticmethod
    def _climatology(
        realized_fwd: Sequence[float],
        decision_idx: Sequence[int],
        horizon_bars: int,
    ) -> list[float]:
        points = len(realized_fwd)
        out = [0.0] * points
        sum_sq = 0.0
        count = 0
        acc = 0
        for i in range(points):
            known_end = MultiOutputEvalService.known_realized_return_end_exclusive(decision_idx, i, horizon_bars)
            while acc < known_end:
                r = realized_fwd[acc]
                sum_sq += r * r
                count += 1
                acc += 1
            out[i] = math.sqrt(sum_sq / count) if count > 0 else 0.0
        return out

    @classmethod
    def _truth_block(
        cls,
        truth: str,
        realized_arg: Sequence[float],
        sigma_map: dict[str, list[float]],
        max_lag: int,
    ) -> TruthBlock:
        qlike_map: dict[str, float] = {}
        losses_map: dict[str, list[float]] = {}
        for k, sig in sigma_map.items():
            qlike_map[k] = VolForecastScore.evaluate(sig, realized_arg).qlike
            losses_map[k] = VolForecastScore.qlike_losses(sig, realized_arg)
        dm_rows: list[DmRow] = []
        for model, baseline in cls.DM_PAIRS:
            c = ForecastAccuracyComparison.compare_losses(losses_map[model], losses_map[baseline], max_lag)
            dm_rows.append(
                DmRow(
                    model=model,
                    baseline=baseline,
                    mean_loss_diff=c.mean_loss_diff,
                    dm_statistic=c.dm_statistic,
                    p_value=c.p_value,
                    model_better_05=c.model_better_at(0.05),
                )
            )
        return TruthBlock(truth=truth, qlike_by_forecaster=qlike_map, dm=dm_rows)
