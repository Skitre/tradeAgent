"""Tests for research continuous factors, Garman-Klass, HAR-RV Ridge OLS, Patton QLIKE, Newey-West DM, and eval."""

from __future__ import annotations

import math
from decimal import Decimal

from wiib_common.market import KlineBar
from wiib_quant.research import (
    AdxAtrRegimeForecaster,
    BarrierLabel,
    BenchmarkCalculator,
    ContinuousFactorBuilder,
    ContinuousFactorForecaster,
    ContinuousFactorParams,
    EvalParams,
    EwmaMomentumForecaster,
    EwmaVolForecaster,
    FactorMath,
    ForecastAccuracyComparison,
    ForecastHorizon,
    HarRvVolForecaster,
    MarketRegime,
    MultiOutputEvalService,
    NormalDistribution,
    QuantCoreForecaster,
    RangeVariance,
    RealizedVarianceSeries,
    RegimeClassificationScore,
    RegimeClassifier,
    RegimeLabeler,
    ResearchEvalService,
    ResearchFeatures,
    ReturnSeries,
    RiskAdjustedMetrics,
    RollingRegression,
    TripleBarrierLabeler,
    VolatilityRiskContext,
    VolatilityRiskTier,
    VolCalibrationReport,
    VolForecastScore,
    VolState,
    VolStateClassifier,
    VolTruthProxyDiagnostic,
    WalkForwardEvaluator,
)


def make_synthetic_5m_series(n: int, seed_wave: float = 0.002, start_ms: int = 1_704_067_200_000) -> list[KlineBar]:
    bars: list[KlineBar] = []
    price = 100.0
    for i in range(n):
        # Smooth multi-frequency oscillation + volatility clustering so GK & HAR-RV are well-conditioned
        vol_scale = 1.0 + 0.8 * math.sin(i / 45.0) ** 2
        ret = seed_wave * vol_scale * math.sin(i / 17.0) + 0.0005 * math.cos(i / 5.0)
        next_p = max(10.0, price * math.exp(ret))
        wick = max(0.001, 0.003 * vol_scale * (1.0 + 0.3 * math.sin(i * 1.3)))
        hi = max(price, next_p) * (1.0 + wick)
        lo = min(price, next_p) * (1.0 - wick)
        vol = 50.0 + 25.0 * (1.0 + math.sin(i / 11.0))
        open_t = start_ms + i * 300_000
        bars.append(
            KlineBar(
                open_time=open_t,
                close_time=open_t + 299_999,
                open=Decimal(f"{price:.6f}"),
                high=Decimal(f"{hi:.6f}"),
                low=Decimal(f"{lo:.6f}"),
                close=Decimal(f"{next_p:.6f}"),
                volume=Decimal(f"{vol:.4f}"),
            )
        )
        price = next_p
    return bars


# ==================== Continuous Factors & Rolling Regression ====================


def test_continuous_factor_series_matches_single_point_and_pit_regression() -> None:
    closes = [100.0 + 2.0 * math.sin(i / 4.0) + 0.1 * i for i in range(60)]
    volumes = [100.0 + 30.0 * math.cos(i / 3.0) for i in range(60)]
    asset_ret = [0.0] + [FactorMath.log_return(closes[i], closes[i - 1]) for i in range(1, 60)]
    bench_ret = [0.0] + [0.8 * asset_ret[i] + 0.001 * math.sin(i) for i in range(1, 60)]
    params = ContinuousFactorParams(
        momentum_lookback=10,
        reversal_lookback=3,
        volume_lookback=12,
        amihud_lookback=12,
        residual_momentum_lookback=8,
        beta_window=15,
    )

    series = ContinuousFactorBuilder.build_series(closes, volumes, asset_ret, bench_ret, params)
    assert len(series) == 61
    for end in (15, 30, 60):
        single = ContinuousFactorBuilder.build(closes, volumes, asset_ret, bench_ret, end, params)
        assert math.isclose(series[end].risk_adjusted_momentum, single.risk_adjusted_momentum, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(series[end].short_reversal, single.short_reversal, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(series[end].volume_z_score, single.volume_z_score, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(series[end].amihud_illiquidity, single.amihud_illiquidity, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(series[end].residual_momentum, single.residual_momentum, rel_tol=1e-9, abs_tol=1e-12)

    # Point-in-time regression check: mutating future index does not affect earlier beta/residual
    r_before = RollingRegression.residual_at(asset_ret, bench_ret, 25, 10)
    asset_mut = list(asset_ret)
    asset_mut[26] = 999.0
    assert RollingRegression.residual_at(asset_mut, bench_ret, 25, 10) == r_before


# ==================== Garman-Klass & HAR-RV Ridge OLS ====================


def test_garman_klass_and_har_rv_ridge_ols() -> None:
    o, h, lo, c = 100.0, 105.0, 96.0, 102.0
    expected_gk = 0.5 * math.log(h / lo) ** 2 - (2.0 * math.log(2.0) - 1.0) * math.log(c / o) ** 2
    assert math.isclose(RangeVariance.garman_klass(o, h, lo, c), expected_gk, rel_tol=1e-12)
    assert RangeVariance.garman_klass(0.0, h, lo, c) == 0.0

    # HAR-RV falls back to EWMA when insufficient bars
    short_bars = make_synthetic_5m_series(50)
    har = HarRvVolForecaster.gk_defaults(0.94)
    ewma = EwmaVolForecaster(0.94)
    assert har.forecast_sigma(ResearchFeatures(short_bars)) == ewma.forecast_sigma(ResearchFeatures(short_bars))

    # With >= 288 + 144 = 432 bars, HAR-RV runs full Ridge OLS + lognormal bias correction
    long_bars = make_synthetic_5m_series(500)
    har_sigma = har.forecast_sigma(ResearchFeatures(long_bars))
    assert math.isfinite(har_sigma) and har_sigma > 0.0
    # Verify non-trivial difference from fallback EWMA
    assert har_sigma != ewma.forecast_sigma(ResearchFeatures(long_bars))

    # RealizedVarianceSeries horizon sums strictly post-decision
    gk_series = RealizedVarianceSeries.per_bar_garman_klass(short_bars)
    h_sums = RealizedVarianceSeries.horizon_sums(gk_series, [5, 10], horizon_bars=4)
    assert math.isclose(h_sums[0], sum(gk_series[6:10]), rel_tol=1e-12)
    assert math.isclose(h_sums[1], sum(gk_series[11:15]), rel_tol=1e-12)


# ==================== Patton QLIKE, Newey-West DM, Calibration, Regime & Permutation ====================


def test_patton_qlike_and_newey_west_diebold_mariano() -> None:
    # QLIKE == 0 when predicted sigma == |realized|, strictly > 0 when mis-specified
    perfect = VolForecastScore.evaluate([0.02, 0.03, 0.04], [0.02, -0.03, 0.04])
    assert math.isclose(perfect.qlike, 0.0, abs_tol=1e-12)
    assert math.isclose(perfect.mse, 0.0, abs_tol=1e-12)

    worse = VolForecastScore.evaluate([0.05, 0.01, 0.09], [0.02, -0.03, 0.04])
    assert worse.qlike > 0.0

    # NormalDistribution CDF symmetry & known values
    assert math.isclose(NormalDistribution.cdf(0.0), 0.5, abs_tol=1e-12)
    assert math.isclose(NormalDistribution.cdf(1.96), 0.9750021, abs_tol=1e-5)

    # Newey-West DM test: strictly lower loss sequence yields positive DM stat & tiny p-value
    model_losses = [0.10 + 0.01 * math.sin(i) for i in range(60)]
    base_losses = [0.25 + 0.01 * math.sin(i) for i in range(60)]
    dm = ForecastAccuracyComparison.compare_losses(model_losses, base_losses, max_lag=5)
    assert dm.mean_loss_diff > 0.14
    assert dm.dm_statistic > 5.0
    assert dm.p_value < 0.001
    assert dm.model_better_at(0.05)

    # VolCalibrationReport
    cal = VolCalibrationReport.evaluate([0.01, 0.02, 0.03, 0.04], [0.01, 0.02, 0.03, 0.04], requested_buckets=2)
    assert cal.bucket_count == 2
    assert math.isclose(cal.realized_to_predicted_ratio, 1.0, rel_tol=1e-9)


def test_regime_classifier_vol_state_risk_context_and_labels() -> None:
    # RegimeClassifier thresholds
    assert RegimeClassifier.classify({"atr_spike_ratio": Decimal("2.1"), "adx": Decimal("60")}).regime == MarketRegime.SHOCK
    assert (
        RegimeClassifier.classify({"atr_spike_ratio": Decimal("1.0"), "adx": Decimal("55"), "plus_di": Decimal("30"), "minus_di": Decimal("10")}).regime
        == MarketRegime.TRENDING_UP
    )
    assert (
        RegimeClassifier.classify({"atr_spike_ratio": Decimal("1.0"), "adx": Decimal("55"), "plus_di": Decimal("10"), "minus_di": Decimal("30")}).regime
        == MarketRegime.TRENDING_DOWN
    )
    assert RegimeClassifier.classify({"atr_spike_ratio": Decimal("1.0"), "adx": Decimal("25")}).regime == MarketRegime.RANGING

    # VolStateClassifier terciles + boundary -> MID
    vsc = VolStateClassifier.from_history([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert vsc.classify(vsc.low_cut) == VolState.MID
    assert vsc.classify(vsc.high_cut) == VolState.MID
    assert vsc.classify(vsc.low_cut - 0.1) == VolState.LOW
    assert vsc.classify(vsc.high_cut + 0.1) == VolState.HIGH

    # VolatilityRiskContext tiers & flags
    short_ctx = VolatilityRiskContext.from_sigma(ForecastHorizon.H6, 0.01, make_synthetic_5m_series(10))
    assert short_ctx.risk_tier == VolatilityRiskTier.UNKNOWN
    assert "VOL_HISTORY_SHORT" in short_ctx.risk_flags

    long_bars = make_synthetic_5m_series(200)
    stressed = VolatilityRiskContext.from_sigma(ForecastHorizon.H6, 0.99, long_bars)
    assert stressed.risk_tier == VolatilityRiskTier.STRESSED
    assert stressed.risk_budget_hint == 0.50
    assert "VOL_STRESSED" in stressed.risk_flags
    assert "vol_context{horizon=6h" in stressed.llm_context

    # TripleBarrierLabeler & RegimeLabeler
    path_up = [
        KlineBar(0, 1, Decimal("100"), Decimal("101"), Decimal("99"), Decimal("100.5"), Decimal("1")),
        KlineBar(2, 3, Decimal("100.5"), Decimal("104"), Decimal("100"), Decimal("103.5"), Decimal("1")),
    ]
    assert TripleBarrierLabeler.label(Decimal("100"), 1.5, 0.02, path_up) == BarrierLabel.UPPER

    # Monotonic trend path has high directionality (>= 1.25) -> TRENDING_UP
    trend_path = [
        KlineBar(i, i + 1, Decimal("100"), Decimal("101"), Decimal("99"), Decimal(f"{100 + i * 2}"), Decimal("1"))
        for i in range(10)
    ]
    assert RegimeLabeler.label(trend_path, baseline_sigma=1.0) == MarketRegime.TRENDING_UP
    assert RegimeLabeler.label(trend_path, baseline_sigma=0.001) == MarketRegime.SHOCK

    # RegimeClassificationScore
    score = RegimeClassificationScore.evaluate(
        [MarketRegime.RANGING, MarketRegime.TRENDING_UP, MarketRegime.SHOCK],
        [MarketRegime.RANGING, MarketRegime.TRENDING_UP, MarketRegime.RANGING],
    )
    assert score.n == 3
    assert math.isclose(score.accuracy, 2 / 3, rel_tol=1e-9)
    assert len(score.confusion_matrix) == 4

    # RiskAdjustedMetrics & Aronson permutation reproducibility
    rs = ReturnSeries(
        name="demo",
        period_returns=[Decimal("0.02"), Decimal("-0.01"), Decimal("0.03"), Decimal("0.01")],
        periods_per_year=365,
    )
    ram = RiskAdjustedMetrics.from_series(rs)
    assert ram.annualized_sharpe > 0
    assert ram.hit_rate == 0.75
    p1 = BenchmarkCalculator.permutation_percentile([1, -1, 1, 1], rs.period_returns, 200, seed=42)
    p2 = BenchmarkCalculator.permutation_percentile([1, -1, 1, 1], rs.period_returns, 200, seed=42)
    assert p1 == p2


# ==================== Purged Walk-Forward & End-to-End Evaluation ====================


def test_purged_walk_forward_windows_and_eval_services() -> None:
    wins = WalkForwardEvaluator.windows(total=200, test_size=20, horizon_bars=12, embargo=4, min_train=60)
    assert len(wins) >= 5
    for w in wins:
        assert w.train_start == 0
        # Strict purge + embargo gap invariant: no training label can overlap test start
        assert w.test_start - w.train_end == 16
        assert w.test_size == 20

    # End-to-end ResearchEvalService, MultiOutputEvalService, and VolTruthProxyDiagnostic
    # Use H6 (72 x 5m bars) on 320 bars with compact EvalParams so walk-forward runs cleanly and fast
    bars = make_synthetic_5m_series(320)
    eval_params = EvalParams(
        k=1.5,
        lam=0.94,
        test_size=24,
        embargo_bars=4,
        min_train=60,
        iterations=50,
        naive_percentile_threshold=0.95,
        seed=42,
        cost_bps=5.0,
    )

    comp = ResearchEvalService.evaluate_bars(
        "BTCUSDT",
        ForecastHorizon.H6,
        bars,
        [EwmaMomentumForecaster(12, 26), ContinuousFactorForecaster.defaults()],
        eval_params,
        feature_lookback_bars=60,
    )
    assert comp.symbol == "BTCUSDT"
    assert comp.horizon_hours == 6
    assert comp.test_points > 0
    assert len(comp.strategies) == 2

    multi = MultiOutputEvalService.evaluate_bars(
        "BTCUSDT",
        ForecastHorizon.H6,
        bars,
        QuantCoreForecaster.defaults(ForecastHorizon.H6),
        eval_params,
        feature_lookback_bars=60,
    )
    assert multi.test_points == comp.test_points
    assert set(multi.vol_baselines.keys()) == {"randomWalk", "prevEwma", "rolling3d", "constant"}
    assert multi.vol_calibration.bucket_count == 5
    assert multi.regime_score.n == multi.test_points
    assert AdxAtrRegimeForecaster().name() == "adx_atr_current"

    diag = VolTruthProxyDiagnostic.run(
        "BTCUSDT",
        ForecastHorizon.H6,
        bars,
        eval_params,
        feature_lookback_bars=60,
    )
    assert [t.truth for t in diag.truths] == ["singleR2", "pathRvClose", "pathRvGk"]
    assert all(len(t.dm) == 5 for t in diag.truths)
