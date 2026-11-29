"""Cryptocurrency technical indicator calculator with scale-8 Decimal parity to Java CryptoIndicatorCalculator."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Context, Decimal, localcontext
from typing import Any

from wiib_common.market.binance_rest import KlineBar

SCALE = 8
ATR_MEAN_RECENT = 30

_ZERO = Decimal("0")
_ONE = Decimal("1")
_TWO = Decimal("2")
_THREE = Decimal("3")
_FIFTY = Decimal("50")
_HUNDRED = Decimal("100")

_Q2 = Decimal("0.01")
_Q4 = Decimal("0.0001")
_Q6 = Decimal("0.000001")
_Q8 = Decimal("0.00000001")
_QUANT_MAP = {2: _Q2, 4: _Q4, 6: _Q6, 8: _Q8}

# Equivalent to Java MathContext(10, RoundingMode.HALF_UP)
_MC_10 = Context(prec=10, rounding=ROUND_HALF_UP)
# Equivalent to Java MathContext.DECIMAL64 (16 sig figs, HALF_EVEN)
_MC_DEC64 = Context(prec=16, rounding=ROUND_HALF_EVEN)
# High precision context for exact single-step division before quantize
_HIGH_PREC = Context(prec=50, rounding=ROUND_HALF_UP)

KlineRow = Sequence[Decimal] | KlineBar


def _div(num: Decimal, den: Decimal, scale: int = SCALE) -> Decimal:
    quant = _QUANT_MAP.get(scale) or (Decimal(10) ** -scale)
    with localcontext(_HIGH_PREC):
        return (num / den).quantize(quant, rounding=ROUND_HALF_UP)


def _scale(val: Decimal, scale: int) -> Decimal:
    quant = _QUANT_MAP.get(scale) or (Decimal(10) ** -scale)
    return val.quantize(quant, rounding=ROUND_HALF_UP)


def _extract_hlcv(klines: Sequence[KlineRow]) -> tuple[list[Decimal], list[Decimal], list[Decimal], list[Decimal]]:
    highs: list[Decimal] = []
    lows: list[Decimal] = []
    closes: list[Decimal] = []
    volumes: list[Decimal] = []
    for k in klines:
        if isinstance(k, KlineBar):
            highs.append(k.high)
            lows.append(k.low)
            closes.append(k.close)
            volumes.append(k.volume)
        else:
            highs.append(k[0])
            lows.append(k[1])
            closes.append(k[2])
            volumes.append(k[3])
    return highs, lows, closes, volumes


class CryptoIndicatorCalculator:
    """Scale-8 Decimal technical indicator calculator matching upstream CryptoIndicatorCalculator."""

    SCALE = SCALE
    ATR_MEAN_RECENT = ATR_MEAN_RECENT

    # ==================== 1. Composite Entry Points ====================

    @classmethod
    def calc_all(cls, bars: Sequence[KlineRow] | None) -> dict[str, Any]:
        """Compute full indicator suite on closed bars (requires >= 30 bars)."""
        if bars is None or len(bars) < 30:
            return {"error": "K线数据不足"}

        highs, lows, closes, volumes = _extract_hlcv(bars)
        size = len(closes)
        r: dict[str, Any] = {}

        # Moving averages (MA / EMA)
        r["ma7"] = cls.ma(closes, 7)
        r["ma25"] = cls.ma(closes, 25)
        if size >= 99:
            r["ma99"] = cls.ma(closes, 99)
        r["ema12"] = cls.ema(closes, 12)
        r["ema20"] = cls.ema(closes, 20)
        r["ema26"] = cls.ema(closes, 26)
        r["ma_alignment"] = cls.ma_alignment(closes)

        # RSI (Wilder RMA)
        rsi_list = cls.rsi_series(closes, 14)
        if rsi_list:
            r["rsi14"] = rsi_list[-1]
            r["rsi14_trend"] = cls.trend_summary(rsi_list, 5)

        # MACD (DIF, DEA, HIST = (DIF-DEA)*2, trend, cross)
        r.update(cls.macd_full(closes, 12, 26, 9))

        # Bollinger Bands (20, 2, population stddev)
        boll = cls.boll(closes, 20, 2)
        if boll:
            r["boll_upper"] = boll["upper"]
            r["boll_mid"] = boll["mid"]
            r["boll_lower"] = boll["lower"]
            r["boll_pb"] = cls.boll_percent_b(closes[-1], boll["upper"], boll["lower"])
            r["boll_bandwidth"] = cls.boll_bandwidth(boll["upper"], boll["lower"], boll["mid"])

        # ATR (Wilder RMA)
        r["atr14"] = cls.atr(highs, lows, closes, 14)

        # KDJ (9, 3, 3)
        kdj = cls.kdj(highs, lows, closes, 9, 3, 3)
        if kdj:
            r["kdj_k"] = kdj["k"]
            r["kdj_d"] = kdj["d"]
            r["kdj_j"] = kdj["j"]

        # ADX / +DI / -DI (14)
        adx_res = cls.adx(highs, lows, closes, 14)
        if adx_res:
            r["adx"] = adx_res["adx"]
            r["plus_di"] = adx_res["plus_di"]
            r["minus_di"] = adx_res["minus_di"]

        # OBV
        obv_list = cls.obv(closes, volumes)
        if obv_list:
            r["obv"] = obv_list[-1]
            r["obv_ma20"] = cls.ma(obv_list, min(20, len(obv_list)))
            r["obv_trend"] = cls.trend_summary(obv_list, 5)

        # Volume
        r["volume_ma20"] = cls.ma(volumes, min(20, size))
        r["volume_ratio"] = cls.volume_ratio(volumes, 20)

        # Close momentum trend
        r["close_trend"] = cls.trend_summary(closes, 5)

        return r

    @classmethod
    def calc_research_snapshot(
        cls,
        bars: Sequence[KlineRow] | None,
        last_closed: bool = False,
    ) -> dict[str, Any]:
        """Lightweight indicator snapshot for research/regime models (11+ fields incl. atr_spike_ratio)."""
        if bars is None or len(bars) < 30:
            return {"error": "K线数据不足"}

        highs, lows, closes, _ = _extract_hlcv(bars)
        r: dict[str, Any] = {}
        r["ma_alignment"] = cls.ma_alignment(closes)

        rsi_list = cls.rsi_series(closes, 14)
        if rsi_list:
            r["rsi14"] = rsi_list[-1]

        macd_res = cls.macd_full(closes, 12, 26, 9)
        for key in ("macd_hist", "macd_hist_trend"):
            if key in macd_res:
                r[key] = macd_res[key]

        boll = cls.boll(closes, 20, 2)
        if boll:
            r["boll_pb"] = cls.boll_percent_b(closes[-1], boll["upper"], boll["lower"])

        atr14 = cls.atr(highs, lows, closes, 14)
        if atr14 is not None:
            r["atr14"] = atr14

        atr_closed_series = cls.atr_series_closed(
            highs,
            lows,
            closes,
            14,
            cls.ATR_MEAN_RECENT + 1,
            last_closed=last_closed,
        )
        if atr_closed_series:
            atr_closed = atr_closed_series[-1]
            r["atr14_closed"] = atr_closed
            atr_mean_30 = cls.tail_mean_excluding_last(atr_closed_series, cls.ATR_MEAN_RECENT)
            if atr_mean_30 is not None and atr_mean_30 > _ZERO:
                r["atr_mean_30_closed"] = atr_mean_30
                r["atr_spike_ratio"] = _div(atr_closed, atr_mean_30, 4)

        adx_res = cls.adx(highs, lows, closes, 14)
        if adx_res:
            r["adx"] = adx_res["adx"]
            r["plus_di"] = adx_res["plus_di"]
            r["minus_di"] = adx_res["minus_di"]

        return r

    # ==================== 2. Percentage Change ====================

    @staticmethod
    def pct_change(from_val: Decimal | None, to_val: Decimal) -> Decimal | None:
        if from_val is None or from_val == _ZERO:
            return None
        return _scale(_div(to_val - from_val, from_val, 6) * _HUNDRED, 2)

    # ==================== 3. Trend Summary ====================

    @staticmethod
    def trend_summary(series: Sequence[Decimal], lookback: int) -> str:
        if len(series) < 2:
            return "unknown"
        n = min(lookback, len(series) - 1)
        up = 0
        down = 0
        for i in range(len(series) - n, len(series)):
            if series[i] > series[i - 1]:
                up += 1
            elif series[i] < series[i - 1]:
                down += 1
        if up == n:
            return f"rising_{n}"
        if down == n:
            return f"falling_{n}"
        if up > down:
            return "mostly_up"
        if down > up:
            return "mostly_down"
        return "sideways"

    # ==================== 4. MA Alignment ====================

    @classmethod
    def ma_alignment(cls, closes: Sequence[Decimal]) -> int:
        m7 = cls.ma(closes, 7)
        m25 = cls.ma(closes, 25)
        if m7 is None or m25 is None:
            return 0
        m99 = cls.ma(closes, 99) if len(closes) >= 99 else None
        if m99 is not None:
            if m7 > m25 and m25 > m99:
                return 1
            if m7 < m25 and m25 < m99:
                return -1
        else:
            if m7 > m25:
                return 1
            if m7 < m25:
                return -1
        return 0

    # ==================== 5. MA / EMA / RMA ====================

    @staticmethod
    def ma(data: Sequence[Decimal], period: int) -> Decimal | None:
        if len(data) < period or period <= 0:
            return None
        total = sum(data[len(data) - period :], _ZERO)
        return _div(total, Decimal(period), SCALE)

    @staticmethod
    def ema(data: Sequence[Decimal], period: int) -> Decimal | None:
        if len(data) < period or period <= 0:
            return None
        k = _div(_TWO, Decimal(period + 1), SCALE)
        one_minus_k = _ONE - k
        ema_val = _div(sum(data[:period], _ZERO), Decimal(period), SCALE)
        for i in range(period, len(data)):
            ema_val = _MC_10.multiply(data[i], k) + _MC_10.multiply(ema_val, one_minus_k)
        return _scale(ema_val, SCALE)

    @staticmethod
    def ema_series(data: Sequence[Decimal], period: int) -> list[Decimal]:
        if len(data) < period or period <= 0:
            return []
        k = _div(_TWO, Decimal(period + 1), SCALE)
        one_minus_k = _ONE - k
        seed = _div(sum(data[:period], _ZERO), Decimal(period), SCALE)
        result = [seed]
        current = seed
        for i in range(period, len(data)):
            current = _MC_10.multiply(data[i], k) + _MC_10.multiply(current, one_minus_k)
            result.append(_scale(current, SCALE))
        return result

    @staticmethod
    def rma_series(data: Sequence[Decimal], period: int) -> list[Decimal]:
        if len(data) < period or period <= 0:
            return []
        p_dec = Decimal(period)
        p_minus_1 = Decimal(period - 1)
        rma = _div(sum(data[:period], _ZERO), p_dec, SCALE)
        result = [rma]
        for i in range(period, len(data)):
            rma = _div(rma * p_minus_1 + data[i], p_dec, SCALE)
            result.append(rma)
        return result

    # ==================== 6. RSI ====================

    @classmethod
    def rsi_series(cls, closes: Sequence[Decimal], period: int) -> list[Decimal]:
        if len(closes) < period + 1 or period <= 0:
            return []
        avg_gain = _ZERO
        avg_loss = _ZERO
        for i in range(1, period + 1):
            diff = closes[i] - closes[i - 1]
            if diff > _ZERO:
                avg_gain += diff
            else:
                avg_loss += abs(diff)
        p_dec = Decimal(period)
        p_minus_1 = Decimal(period - 1)
        avg_gain = _div(avg_gain, p_dec, SCALE)
        avg_loss = _div(avg_loss, p_dec, SCALE)

        result = [cls._calc_rsi_value(avg_gain, avg_loss)]
        for i in range(period + 1, len(closes)):
            diff = closes[i] - closes[i - 1]
            if diff > _ZERO:
                avg_gain = _div(avg_gain * p_minus_1 + diff, p_dec, SCALE)
                avg_loss = _div(avg_loss * p_minus_1, p_dec, SCALE)
            else:
                avg_gain = _div(avg_gain * p_minus_1, p_dec, SCALE)
                avg_loss = _div(avg_loss * p_minus_1 + abs(diff), p_dec, SCALE)
            result.append(cls._calc_rsi_value(avg_gain, avg_loss))
        return result

    @staticmethod
    def _calc_rsi_value(avg_gain: Decimal, avg_loss: Decimal) -> Decimal:
        if avg_loss == _ZERO:
            return _HUNDRED
        rs = _div(avg_gain, avg_loss, SCALE)
        return _HUNDRED - _div(_HUNDRED, _ONE + rs, 2)

    # ==================== 7. MACD ====================

    @classmethod
    def macd_full(
        cls,
        closes: Sequence[Decimal],
        fast: int,
        slow: int,
        signal: int,
    ) -> dict[str, Any]:
        r: dict[str, Any] = {}
        if len(closes) < slow + signal:
            r["macd_dif"] = _ZERO
            r["macd_dea"] = _ZERO
            r["macd_hist"] = _ZERO
            return r

        ema_fast = cls.ema_series(closes, fast)
        ema_slow = cls.ema_series(closes, slow)
        start = len(ema_fast) - len(ema_slow)
        dif_series = [ema_fast[i + start] - ema_slow[i] for i in range(len(ema_slow))]
        dea_series = cls.ema_series(dif_series, signal)

        dif = _scale(dif_series[-1], SCALE)
        dea = _scale(dea_series[-1], SCALE)
        hist = _scale((dif - dea) * _TWO, SCALE)

        r["macd_dif"] = dif
        r["macd_dea"] = dea
        r["macd_hist"] = hist

        hist_len = min(len(dea_series), len(dif_series))
        if hist_len >= 3:
            dif_offset = len(dif_series) - hist_len
            dea_offset = len(dea_series) - hist_len
            hist_series = [
                (dif_series[i + dif_offset] - dea_series[i + dea_offset]) * _TWO
                for i in range(hist_len)
            ]
            r["macd_hist_trend"] = cls.trend_summary(hist_series, 5)

            if len(dif_series) >= 2 and len(dea_series) >= 2:
                prev_dif = dif_series[-2]
                prev_dea = dea_series[-2]
                if prev_dif <= prev_dea and dif > dea:
                    r["macd_cross"] = "golden"
                elif prev_dif >= prev_dea and dif < dea:
                    r["macd_cross"] = "death"
        return r

    # ==================== 8. Bollinger Bands ====================

    @classmethod
    def boll(cls, closes: Sequence[Decimal], period: int, mult: int) -> dict[str, Decimal]:
        mid = cls.ma(closes, period)
        if mid is None:
            return {}
        sum_sq = _ZERO
        for i in range(len(closes) - period, len(closes)):
            diff = closes[i] - mid
            sum_sq += diff * diff
        variance = _MC_DEC64.divide(sum_sq, Decimal(period))
        std = Decimal(str(math.sqrt(float(variance))))
        band = std * Decimal(mult)
        return {
            "upper": _scale(mid + band, SCALE),
            "mid": mid,
            "lower": _scale(mid - band, SCALE),
        }

    @staticmethod
    def boll_percent_b(close: Decimal, upper: Decimal, lower: Decimal) -> Decimal:
        rng = upper - lower
        if rng == _ZERO:
            return _FIFTY
        return _scale(_div(close - lower, rng, 4) * _HUNDRED, 2)

    @staticmethod
    def boll_bandwidth(upper: Decimal, lower: Decimal, mid: Decimal) -> Decimal:
        if mid == _ZERO:
            return _ZERO
        return _scale(_div(upper - lower, mid, 6) * _HUNDRED, 2)

    # ==================== 9. ATR (Wilder/RMA) ====================

    @classmethod
    def atr(
        cls,
        highs: Sequence[Decimal],
        lows: Sequence[Decimal],
        closes: Sequence[Decimal],
        period: int,
    ) -> Decimal | None:
        if len(closes) < period + 1 or period <= 0:
            return None
        trs: list[Decimal] = []
        for i in range(1, len(closes)):
            hl = abs(highs[i] - lows[i])
            hc = abs(highs[i] - closes[i - 1])
            lc = abs(lows[i] - closes[i - 1])
            trs.append(max(hl, hc, lc))
        atr_list = cls.rma_series(trs, period)
        return atr_list[-1] if atr_list else None

    @classmethod
    def atr_series_closed(
        cls,
        highs: Sequence[Decimal] | None,
        lows: Sequence[Decimal] | None,
        closes: Sequence[Decimal] | None,
        period: int,
        recent: int,
        *,
        last_closed: bool = False,
    ) -> list[Decimal]:
        if highs is None or lows is None or closes is None or period <= 0 or recent <= 0:
            return []
        size = min(len(highs), len(lows), len(closes))
        closed_size = max(0, size if last_closed else size - 1)
        if closed_size < period + 1:
            return []
        trs: list[Decimal] = []
        for i in range(1, closed_size):
            hl = abs(highs[i] - lows[i])
            hc = abs(highs[i] - closes[i - 1])
            lc = abs(lows[i] - closes[i - 1])
            trs.append(max(hl, hc, lc))
        atr_list = cls.rma_series(trs, period)
        if not atr_list:
            return []
        start = max(0, len(atr_list) - recent)
        return atr_list[start:]

    @staticmethod
    def tail_mean_excluding_last(series: Sequence[Decimal] | None, recent: int) -> Decimal | None:
        if series is None or recent <= 0 or len(series) < recent + 1:
            return None
        end_exclusive = len(series) - 1
        total = _ZERO
        for i in range(end_exclusive - recent, end_exclusive):
            val = series[i]
            if val is None:
                return None
            total += val
        return _div(total, Decimal(recent), SCALE)

    # ==================== 10. KDJ ====================

    @staticmethod
    def kdj(
        highs: Sequence[Decimal],
        lows: Sequence[Decimal],
        closes: Sequence[Decimal],
        n: int,
        m1: int,
        m2: int,
    ) -> dict[str, Decimal]:
        if len(closes) < n or n <= 0:
            return {}
        rsv_list: list[Decimal] = []
        for i in range(n - 1, len(closes)):
            hh = max(highs[i - n + 1 : i + 1])
            ll = min(lows[i - n + 1 : i + 1])
            rng = hh - ll
            if rng == _ZERO:
                rsv = _FIFTY
            else:
                rsv = _div(closes[i] - ll, rng, SCALE) * _HUNDRED
            rsv_list.append(rsv)

        k_val = _FIFTY
        d_val = _FIFTY
        m1d = Decimal(m1)
        m2d = Decimal(m2)
        m1m1 = Decimal(m1 - 1)
        m2m1 = Decimal(m2 - 1)
        for rsv in rsv_list:
            k_val = _div(rsv + m1m1 * k_val, m1d, SCALE)
            d_val = _div(k_val + m2m1 * d_val, m2d, SCALE)
        j_val = k_val * _THREE - d_val * _TWO
        return {
            "k": _scale(k_val, 2),
            "d": _scale(d_val, 2),
            "j": _scale(j_val, 2),
        }

    # ==================== 11. ADX (+DI / -DI) ====================

    @classmethod
    def adx(
        cls,
        highs: Sequence[Decimal],
        lows: Sequence[Decimal],
        closes: Sequence[Decimal],
        period: int,
    ) -> dict[str, Decimal]:
        if len(closes) < period * 2 + 1 or period <= 0:
            return {}
        plus_dm: list[Decimal] = []
        minus_dm: list[Decimal] = []
        tr: list[Decimal] = []
        for i in range(1, len(closes)):
            up_move = highs[i] - highs[i - 1]
            down_move = lows[i - 1] - lows[i]
            plus_dm.append(up_move if (up_move > down_move and up_move > _ZERO) else _ZERO)
            minus_dm.append(down_move if (down_move > up_move and down_move > _ZERO) else _ZERO)
            hl = abs(highs[i] - lows[i])
            hc = abs(highs[i] - closes[i - 1])
            lc = abs(lows[i] - closes[i - 1])
            tr.append(max(hl, hc, lc))

        atr_list = cls.rma_series(tr, period)
        plus_smooth = cls.rma_series(plus_dm, period)
        minus_smooth = cls.rma_series(minus_dm, period)
        length = min(len(atr_list), len(plus_smooth), len(minus_smooth))
        if length < period:
            return {}

        dx_list: list[Decimal] = []
        last_plus_di = _ZERO
        last_minus_di = _ZERO
        for i in range(length):
            atr_val = atr_list[i]
            if atr_val == _ZERO:
                dx_list.append(_ZERO)
                continue
            pdi = _div(plus_smooth[i], atr_val, SCALE) * _HUNDRED
            mdi = _div(minus_smooth[i], atr_val, SCALE) * _HUNDRED
            di_sum = pdi + mdi
            dx = _ZERO if di_sum == _ZERO else _div(abs(pdi - mdi), di_sum, SCALE) * _HUNDRED
            dx_list.append(dx)
            last_plus_di = pdi
            last_minus_di = mdi

        adx_list = cls.rma_series(dx_list, period)
        if not adx_list:
            return {}
        return {
            "adx": _scale(adx_list[-1], 2),
            "plus_di": _scale(last_plus_di, 2),
            "minus_di": _scale(last_minus_di, 2),
        }

    # ==================== 12. OBV ====================

    @staticmethod
    def obv(closes: Sequence[Decimal], volumes: Sequence[Decimal]) -> list[Decimal]:
        if len(closes) < 2:
            return []
        obv_val = _ZERO
        result = [obv_val]
        for i in range(1, len(closes)):
            if closes[i] > closes[i - 1]:
                obv_val += volumes[i]
            elif closes[i] < closes[i - 1]:
                obv_val -= volumes[i]
            result.append(obv_val)
        return result

    # ==================== 13. Volume Ratio ====================

    @classmethod
    def volume_ratio(cls, volumes: Sequence[Decimal], period: int) -> Decimal | None:
        if len(volumes) < period + 1:
            return None
        avg = cls.ma(volumes, period)
        if avg is None or avg == _ZERO:
            return None
        return _div(volumes[-1], avg, 2)

    # ==================== 14. Kline Parsing ====================

    @staticmethod
    def parse_klines(raw_json: str | None) -> list[list[Decimal]]:
        """Parse Binance raw kline JSON into rows [High, Low, Close, Volume, TakerBuyBaseVol, OpenTime, CloseTime]."""
        if not raw_json or not raw_json.strip():
            return []
        arr = json.loads(raw_json)
        out: list[list[Decimal]] = []
        for k in arr:
            taker_buy_vol = Decimal(str(k[9])) if len(k) > 9 else _ZERO
            out.append(
                [
                    Decimal(str(k[2])),  # [0] High
                    Decimal(str(k[3])),  # [1] Low
                    Decimal(str(k[4])),  # [2] Close
                    Decimal(str(k[5])),  # [3] Volume
                    taker_buy_vol,       # [4] TakerBuyBaseAssetVolume
                    Decimal(str(k[0])),  # [5] OpenTime
                    Decimal(str(k[6])),  # [6] CloseTime
                ]
            )
        return out

    # ==================== 15. Taker Buy Ratio ====================

    @staticmethod
    def calc_taker_buy_ratio(klines: Sequence[Sequence[Decimal]] | None, bars: int) -> float:
        """Taker buy volume / total volume over trailing `bars` rows; returns 0.5 on insufficient/zero volume."""
        if klines is None or bars <= 0 or len(klines) < bars:
            return 0.5
        total_vol = _ZERO
        total_taker_buy = _ZERO
        for i in range(len(klines) - bars, len(klines)):
            row = klines[i]
            if len(row) < 5:
                return 0.5
            total_vol += row[3]
            total_taker_buy += row[4]
        if total_vol == _ZERO:
            return 0.5
        return float(_div(total_taker_buy, total_vol, SCALE))

    taker_buy_ratio = calc_taker_buy_ratio
