"""Pure neutral K-line structure & geometry calculator (NO FVG/OB/regime labels)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Context, Decimal, localcontext
from typing import Any

from wiib_common.market.binance_rest import KlineBar
from wiib_quant.indicators.calculator import CryptoIndicatorCalculator

CALC_SCALE = 10
RATIO_SCALE = 6

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_HUNDRED = Decimal("100")

_Q_CALC = Decimal("0.0000000001")
_Q_RATIO = Decimal("0.000001")
_OUT_MC = Context(prec=10, rounding=ROUND_HALF_UP)
_HIGH_PREC = Context(prec=50, rounding=ROUND_HALF_UP)


@dataclass(frozen=True, slots=True)
class StructureParams:
    """Configurable geometry parameters matching upstream KlineStructureCalculator.Params."""

    swing_window: int = 6
    equal_segments: int = 3
    last_n: int = 20
    focus_radius: int = 3
    top_volume_bars: int = 8
    ma_periods: tuple[int, ...] = (20, 60)
    atr_period: int = 14
    vol_bin_count: int = 24
    vol_bin_top: int = 8
    recent_swing_levels: int = 5

    @classmethod
    def defaults(cls) -> StructureParams:
        return cls()


Params = StructureParams


@dataclass(frozen=True, slots=True)
class _Swing:
    idx: int
    type: str
    price: Decimal
    time_ms: int
    close: Decimal


def _trim(v: Decimal) -> Decimal:
    """Strip trailing zeros while keeping plain decimal representation (no scientific notation)."""
    if v == _ZERO:
        return _ZERO
    s = format(v.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return Decimal(s)


def _price(v: Decimal | None) -> Decimal | None:
    if v is None:
        return None
    return _trim(_OUT_MC.plus(v))


def _volume(v: Decimal | None) -> Decimal | None:
    if v is None:
        return None
    return _trim(_OUT_MC.plus(v))


def _divide(a: Decimal, b: Decimal) -> Decimal:
    if b == _ZERO:
        return _ZERO
    with localcontext(_HIGH_PREC):
        return (a / b).quantize(_Q_CALC, rounding=ROUND_HALF_UP)


def _pct(num: Decimal | None, den: Decimal | None) -> Decimal | None:
    if num is None or den is None or den == _ZERO:
        return None
    with localcontext(_HIGH_PREC):
        return _trim(((num * _HUNDRED) / den).quantize(_Q_RATIO, rounding=ROUND_HALF_UP))


def _ratio(num: Decimal, den: Decimal) -> Decimal:
    return _divide(num, den).quantize(_Q_RATIO, rounding=ROUND_HALF_UP)


def _extreme_idx(values: Sequence[Decimal], *, find_max: bool) -> int:
    idx = 0
    for i in range(1, len(values)):
        if (values[i] > values[idx]) if find_max else (values[i] < values[idx]):
            idx = i
    return idx


def _sum_slice(values: Sequence[Decimal], start: int, end: int) -> Decimal:
    return sum(values[start:end], _ZERO)


def _tail(items: list[Any], n: int) -> list[Any]:
    if n <= 0 or len(items) <= n:
        return items
    return items[len(items) - n :]


class KlineStructureCalculator:
    """Pure neutral fact-layer geometry over OHLCV bars (all 12 sections + errors/warnings)."""

    Params = StructureParams

    @classmethod
    def compute(
        cls,
        bars: Sequence[KlineBar] | None,
        params: StructureParams | None = None,
    ) -> dict[str, Any]:
        p = params or StructureParams.defaults()
        errors = cls._validate(bars)
        if errors:
            return {
                "errors": errors,
                "warnings": [],
                "meta": {"bar_count": 0 if bars is None else len(bars)},
            }

        assert bars is not None
        n = len(bars)
        warnings: list[str] = []
        times = [b.open_time for b in bars]
        opens = [b.open for b in bars]
        highs = [b.high for b in bars]
        lows = [b.low for b in bars]
        closes = [b.close for b in bars]
        vols = [b.volume for b in bars]

        cls._collect_warnings(bars, n, p, warnings)

        vol_total = _sum_slice(vols, 0, n)
        vol_avg = _divide(vol_total, Decimal(n))
        swings = cls._find_swings(highs, lows, closes, times, p.swing_window)

        return {
            "errors": [],
            "warnings": warnings,
            "meta": cls._build_meta(n, times, p),
            "range": cls._build_range(opens, highs, lows, closes, times, n),
            "bar_stats": cls._build_bar_stats(opens, highs, lows, closes, n),
            "swings": [cls._swing_map(s) for s in swings],
            "segments_equal": cls._build_equal_segments(
                n, p.equal_segments, opens, highs, lows, closes, vols, vol_avg
            ),
            "segments_swing": cls._build_swing_segments(
                swings, n, opens, highs, lows, closes, vols, vol_avg
            ),
            "volume": cls._build_volume(opens, highs, lows, closes, vols, times, n, p, vol_total, vol_avg),
            "volatility": cls._build_volatility(highs, lows, closes, n, p, warnings),
            "ma_context": cls._build_ma_context(closes, p, warnings),
            "levels": cls._build_levels(highs, lows, vols, swings, p),
            "focus_bars": cls._build_focus_bars(bars, highs, lows, vols, n, p),
        }

    # ==================== Validation & Warnings ====================

    @staticmethod
    def _validate(bars: Sequence[KlineBar] | None) -> list[str]:
        if bars is None:
            return ["bars is null"]
        if len(bars) == 0:
            return ["bars is empty"]
        errors: list[str] = []
        for i, b in enumerate(bars):
            if (
                b is None
                or b.open is None
                or b.high is None
                or b.low is None
                or b.close is None
                or b.volume is None
            ):
                errors.append(f"bar[{i}] has null field")
            else:
                if b.high < b.low:
                    errors.append(f"bar[{i}] high < low")
                if b.volume < _ZERO:
                    errors.append(f"bar[{i}] volume < 0")
            if len(errors) >= 5:
                errors.append("...")
                break
        return errors

    @staticmethod
    def _collect_warnings(
        bars: Sequence[KlineBar],
        n: int,
        p: StructureParams,
        warnings: list[str],
    ) -> None:
        if n < 30:
            warnings.append(f"short_series:bar_count={n}")
        if p.swing_window * 2 + 1 > n:
            warnings.append("swing_window_too_large_for_series")
        inconsistent = 0
        for b in bars:
            body_high = max(b.open, b.close)
            body_low = min(b.open, b.close)
            if b.high < body_high or b.low > body_low:
                inconsistent += 1
        if inconsistent > 0:
            warnings.append(f"ohlc_inconsistent_bars={inconsistent}")

    # ==================== meta / range / bar_stats ====================

    @staticmethod
    def _build_meta(n: int, times: list[int], p: StructureParams) -> dict[str, Any]:
        return {
            "bar_count": n,
            "start_time_ms": times[0],
            "end_time_ms": times[n - 1],
            "duration_ms": times[n - 1] - times[0],
            "swing_window": p.swing_window,
        }

    @staticmethod
    def _build_range(
        opens: list[Decimal],
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
        times: list[int],
        n: int,
    ) -> dict[str, Any]:
        o0 = opens[0]
        c_n = closes[n - 1]
        change = c_n - o0
        hi_idx = _extreme_idx(highs, find_max=True)
        lo_idx = _extreme_idx(lows, find_max=False)
        hi = highs[hi_idx]
        lo = lows[lo_idx]
        amp = hi - lo
        return {
            "open": _price(o0),
            "close": _price(c_n),
            "change": _price(change),
            "change_pct": _pct(change, o0),
            "high": _price(hi),
            "low": _price(lo),
            "high_idx": hi_idx,
            "low_idx": lo_idx,
            "high_time_ms": times[hi_idx],
            "low_time_ms": times[lo_idx],
            "amplitude": _price(amp),
            "amplitude_pct": _pct(amp, o0),
        }

    @staticmethod
    def _build_bar_stats(
        opens: list[Decimal],
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
        n: int,
    ) -> dict[str, Any]:
        up = 0
        down = 0
        flat = 0
        body_sum = _ZERO
        range_sum = _ZERO
        for i in range(n):
            if closes[i] > opens[i]:
                up += 1
            elif closes[i] < opens[i]:
                down += 1
            else:
                flat += 1
            body_sum += abs(closes[i] - opens[i])
            range_sum += highs[i] - lows[i]
        cnt = Decimal(n)
        return {
            "up_bars": up,
            "down_bars": down,
            "flat_bars": flat,
            "avg_body": _price(_divide(body_sum, cnt)),
            "avg_range": _price(_divide(range_sum, cnt)),
        }

    # ==================== Swings (Anti-Repaint) ====================

    @staticmethod
    def _find_swings(
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
        times: list[int],
        window: int,
    ) -> list[_Swing]:
        out: list[_Swing] = []
        n = len(highs)
        if window <= 0 or n < window * 2 + 1:
            return out
        for i in range(window, n - window):
            is_high = True
            is_low = True
            hi_i = highs[i]
            lo_i = lows[i]
            for j in range(i - window, i + window + 1):
                if highs[j] > hi_i:
                    is_high = False
                if lows[j] < lo_i:
                    is_low = False
                if not is_high and not is_low:
                    break
            if is_high:
                out.append(_Swing(i, "H", hi_i, times[i], closes[i]))
            if is_low:
                out.append(_Swing(i, "L", lo_i, times[i], closes[i]))
        return out

    @staticmethod
    def _swing_map(s: _Swing) -> dict[str, Any]:
        return {
            "idx": s.idx,
            "type": s.type,
            "price": _price(s.price),
            "time_ms": s.time_ms,
            "close": _price(s.close),
        }

    # ==================== Segments ====================

    @staticmethod
    def _segment_stats(
        i0: int,
        i1: int,
        opens: list[Decimal],
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
        vols: list[Decimal],
        global_vol_avg: Decimal,
    ) -> dict[str, Any]:
        o = opens[i0]
        c = closes[i1 - 1]
        h = max(highs[i0:i1])
        lo = min(lows[i0:i1])
        cnt = i1 - i0
        vsum = _sum_slice(vols, i0, i1)
        vavg = _divide(vsum, Decimal(cnt))
        ch = c - o
        return {
            "i0": i0,
            "i1": i1,
            "bar_count": cnt,
            "open": _price(o),
            "close": _price(c),
            "change": _price(ch),
            "change_pct": _pct(ch, o),
            "high": _price(h),
            "low": _price(lo),
            "volume_sum": _volume(vsum),
            "volume_avg": _volume(vavg),
            "volume_ratio": _ratio(vavg, global_vol_avg) if global_vol_avg > _ZERO else None,
        }

    @classmethod
    def _build_equal_segments(
        cls,
        n: int,
        k: int,
        opens: list[Decimal],
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
        vols: list[Decimal],
        vol_avg: Decimal,
    ) -> list[dict[str, Any]]:
        if k <= 0 or n <= 0:
            return []
        k = min(k, n)
        out: list[dict[str, Any]] = []
        for s in range(k):
            i0 = (s * n) // k
            i1 = ((s + 1) * n) // k
            seg = cls._segment_stats(i0, i1, opens, highs, lows, closes, vols, vol_avg)
            seg["seg_index"] = s
            out.append(seg)
        return out

    @classmethod
    def _build_swing_segments(
        cls,
        swings: list[_Swing],
        n: int,
        opens: list[Decimal],
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
        vols: list[Decimal],
        vol_avg: Decimal,
    ) -> list[dict[str, Any]]:
        if not swings:
            return []
        cuts = sorted({0, *(s.idx for s in swings), n - 1})
        if len(cuts) < 2:
            return []
        by_idx: dict[int, list[_Swing]] = {}
        for s in swings:
            by_idx.setdefault(s.idx, []).append(s)

        out: list[dict[str, Any]] = []
        for i in range(len(cuts) - 1):
            a, b = cuts[i], cuts[i + 1]
            # Overlapping boundary [a, b+1) by design
            seg = cls._segment_stats(a, b + 1, opens, highs, lows, closes, vols, vol_avg)
            seg["from_swing"] = cls._swing_ref(a, by_idx.get(a))
            seg["to_swing"] = cls._swing_ref(b, by_idx.get(b))
            out.append(seg)
        return out

    @staticmethod
    def _swing_ref(idx: int, at: list[_Swing] | None) -> dict[str, Any]:
        m: dict[str, Any] = {"idx": idx}
        if at:
            m["types"] = [s.type for s in at]
            m["price"] = _price(at[0].price)
        return m

    # ==================== Volume ====================

    @staticmethod
    def _build_volume(
        opens: list[Decimal],
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
        vols: list[Decimal],
        times: list[int],
        n: int,
        p: StructureParams,
        vol_total: Decimal,
        vol_avg: Decimal,
    ) -> dict[str, Any]:
        max_idx = _extreme_idx(vols, find_max=True)
        ln = min(p.last_n, n)
        last_avg = _divide(_sum_slice(vols, n - ln, n), Decimal(ln)) if ln > 0 else _ZERO

        # Sort by volume DESC, tie-break idx ASC
        top_idx = sorted(range(n), key=lambda i: (-vols[i], i))
        top_bars: list[dict[str, Any]] = []
        for i in top_idx[: min(max(0, p.top_volume_bars), n)]:
            top_bars.append(
                {
                    "idx": i,
                    "time_ms": times[i],
                    "volume": _volume(vols[i]),
                    "open": _price(opens[i]),
                    "high": _price(highs[i]),
                    "low": _price(lows[i]),
                    "close": _price(closes[i]),
                    "body": _price(closes[i] - opens[i]),
                }
            )
        return {
            "total": _volume(vol_total),
            "avg": _volume(vol_avg),
            "max": _volume(vols[max_idx]),
            "max_idx": max_idx,
            "max_time_ms": times[max_idx],
            "last_n": ln,
            "last_n_avg": _volume(last_avg),
            "last_n_ratio": _ratio(last_avg, vol_avg) if vol_avg > _ZERO else None,
            "top_bars": top_bars,
        }

    # ==================== Volatility ====================

    @classmethod
    def _build_volatility(
        cls,
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
        n: int,
        p: StructureParams,
        warnings: list[str],
    ) -> dict[str, Any]:
        trs = cls._true_ranges(highs, lows, closes)
        atr = CryptoIndicatorCalculator.atr(highs, lows, closes, p.atr_period)
        if atr is None:
            warnings.append(f"atr_insufficient:period={p.atr_period}")
        c_n = closes[n - 1]
        tr_n = len(trs)
        atr_p = min(p.atr_period, tr_n)
        ln = min(p.last_n, tr_n)

        all_tr = _divide(_sum_slice(trs, 0, tr_n), Decimal(tr_n)) if tr_n > 0 else None
        last_tr = _divide(_sum_slice(trs, tr_n - ln, tr_n), Decimal(ln)) if ln > 0 else None
        avg_tr_14 = (
            _price(_divide(_sum_slice(trs, tr_n - atr_p, tr_n), Decimal(atr_p)))
            if atr_p > 0
            else None
        )
        return {
            "atr_period": p.atr_period,
            "atr14": None if atr is None else _price(atr),
            "atr14_pct": None if atr is None else _pct(atr, c_n),
            "avg_tr_14": avg_tr_14,
            "avg_tr_all": None if all_tr is None else _price(all_tr),
            "last_n": ln,
            "avg_tr_last_n": None if last_tr is None else _price(last_tr),
            "avg_tr_last_n_ratio": (
                _ratio(last_tr, all_tr) if (last_tr is not None and all_tr is not None and all_tr > _ZERO) else None
            ),
        }

    @staticmethod
    def _true_ranges(
        highs: list[Decimal],
        lows: list[Decimal],
        closes: list[Decimal],
    ) -> list[Decimal]:
        trs: list[Decimal] = []
        for i in range(1, len(highs)):
            hl = abs(highs[i] - lows[i])
            hc = abs(highs[i] - closes[i - 1])
            lc = abs(lows[i] - closes[i - 1])
            trs.append(max(hl, hc, lc))
        return trs

    # ==================== MA Context ====================

    @staticmethod
    def _build_ma_context(
        closes: list[Decimal],
        p: StructureParams,
        warnings: list[str],
    ) -> dict[str, Any]:
        c_n = closes[-1]
        m: dict[str, Any] = {"close": _price(c_n)}
        got: list[Decimal] = []
        for period in p.ma_periods:
            mv = CryptoIndicatorCalculator.ma(closes, period)
            key = f"ma{period}"
            m[key] = None if mv is None else _price(mv)
            if mv is None:
                m[f"close_vs_{key}"] = None
                m[f"close_vs_{key}_pct"] = None
                warnings.append(f"ma_insufficient:period={period}")
            else:
                m[f"close_vs_{key}"] = _price(c_n - mv)
                m[f"close_vs_{key}_pct"] = _pct(c_n - mv, mv)
                got.append(mv)
        if len(got) == len(p.ma_periods) and got:
            if all(c_n > v for v in got):
                m["stacked"] = "above_all"
            elif all(c_n < v for v in got):
                m["stacked"] = "below_all"
            else:
                m["stacked"] = "mixed"
        else:
            m["stacked"] = None
        return m

    # ==================== Levels & Volume Bins ====================

    @classmethod
    def _build_levels(
        cls,
        highs: list[Decimal],
        lows: list[Decimal],
        vols: list[Decimal],
        swings: list[_Swing],
        p: StructureParams,
    ) -> dict[str, Any]:
        recent_h = [_price(s.price) for s in swings if s.type == "H"]
        recent_l = [_price(s.price) for s in swings if s.type == "L"]
        return {
            "vol_bin_count": p.vol_bin_count,
            "vol_bins": cls._vol_bins(highs, lows, vols, p.vol_bin_count, p.vol_bin_top),
            "recent_swing_highs": _tail(recent_h, p.recent_swing_levels),
            "recent_swing_lows": _tail(recent_l, p.recent_swing_levels),
        }

    @staticmethod
    def _vol_bins(
        highs: list[Decimal],
        lows: list[Decimal],
        vols: list[Decimal],
        bin_count: int,
        top: int,
    ) -> list[dict[str, Any]]:
        if bin_count <= 0 or not vols:
            return []
        lo = min(lows)
        hi = max(highs)
        if hi <= lo:
            return [
                {
                    "bin_lo": _price(lo),
                    "bin_hi": _price(hi),
                    "volume": _volume(_sum_slice(vols, 0, len(vols))),
                    "share_pct": _HUNDRED.quantize(_Q_RATIO, rounding=ROUND_HALF_UP),
                }
            ]
        width = _divide(hi - lo, Decimal(bin_count))
        buckets = [_ZERO] * bin_count
        with localcontext(_HIGH_PREC):
            for i in range(len(vols)):
                mid = ((highs[i] + lows[i]) / _TWO).quantize(_Q_CALC, rounding=ROUND_HALF_UP)
                bi = int(((mid - lo) / width).to_integral_value(rounding=ROUND_FLOOR))
                bi = max(0, min(bi, bin_count - 1))
                buckets[bi] += vols[i]
        total = sum(buckets, _ZERO)
        if total == _ZERO:
            total = _ONE
        items: list[dict[str, Any]] = []
        for i in range(bin_count):
            if buckets[i] <= _ZERO:
                continue
            items.append(
                {
                    "bin_lo": _price(lo + width * Decimal(i)),
                    "bin_hi": _price(lo + width * Decimal(i + 1)),
                    "volume": _volume(buckets[i]),
                    "share_pct": _pct(buckets[i], total),
                }
            )
        # Stable sort descending by volume (preserves ascending bin_lo order on ties)
        items.sort(key=lambda x: x["volume"], reverse=True)
        return items[: min(max(0, top), len(items))]

    # ==================== Focus Bars ====================

    @classmethod
    def _build_focus_bars(
        cls,
        bars: Sequence[KlineBar],
        highs: list[Decimal],
        lows: list[Decimal],
        vols: list[Decimal],
        n: int,
        p: StructureParams,
    ) -> dict[str, Any]:
        ln = min(p.last_n, n)
        last = [cls._bar_map(i, bars[i]) for i in range(max(0, n - ln), n)]
        return {
            "last": last,
            "around_high": cls._slice_around(bars, _extreme_idx(highs, find_max=True), p.focus_radius),
            "around_low": cls._slice_around(bars, _extreme_idx(lows, find_max=False), p.focus_radius),
            "around_max_volume": cls._slice_around(bars, _extreme_idx(vols, find_max=True), p.focus_radius),
        }

    @classmethod
    def _slice_around(cls, bars: Sequence[KlineBar], center: int, radius: int) -> list[dict[str, Any]]:
        i0 = max(0, center - radius)
        i1 = min(len(bars), center + radius + 1)
        return [cls._bar_map(i, bars[i]) for i in range(i0, i1)]

    @staticmethod
    def _bar_map(idx: int, b: KlineBar) -> dict[str, Any]:
        return {
            "idx": idx,
            "t": b.open_time,
            "o": _price(b.open),
            "h": _price(b.high),
            "l": _price(b.low),
            "c": _price(b.close),
            "v": _volume(b.volume),
        }
