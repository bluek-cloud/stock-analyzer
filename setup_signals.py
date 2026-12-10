"""Shared, causal setup definitions for live analysis and historical scans."""
import numpy as np
import pandas as pd

SIGNAL_VERSION = "3"
SETUP_NAMES = {
    "BULLISH_DIVERGENCE": "RSI/OBV 상승 다이버전스",
    "BOLLINGER_SQUEEZE_BREAKOUT": "볼린저 스퀴즈 거래량 동반 상방 돌파",
    "BULLISH_ENGULFING": "상승 장악형",
    "HAMMER_BOTTOM": "바닥권 망치형",
    "MA200_PULLBACK": "200봉 이동평균 지지 및 5봉선 반등",
    "BOX_BREAKOUT": "20봉 박스권 거래량 동반 상방 돌파",
}


def normalize_price_data(df):
    """Normalize only bounded rounding artifacts; reject substantive bad bars.

    Integer adjusted prices may put a close one unit outside the reported
    high/low. Allow at most one unit (0.01 for fractional quotes), also capped
    at 0.1% of the price (supporting 1-won rounding for quotes >= 1,000 KRW).
    Never change the open, close or volume.
    """
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required).issubset(df.columns):
        raise ValueError("시가·고가·저가·종가·거래량 데이터가 필요합니다.")
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("가격 데이터 날짜는 중복 없이 오름차순이어야 합니다.")
    out = df.copy()
    out[required] = out[required].apply(pd.to_numeric, errors="coerce")
    # Some feeds encode suspended sessions as zero O/H/L with a valid close.
    suspended = (out['Volume'] == 0) & (out['Close'] > 0) & out[['Open', 'High', 'Low']].eq(0).all(axis=1)
    for column in ('Open', 'High', 'Low'):
        out.loc[suspended, column] = out.loc[suspended, 'Close']
    prices = out[["Open", "High", "Low", "Close"]]
    if (not np.isfinite(out[required].to_numpy(dtype=float)).all()
            or (prices <= 0).any().any() or (out["Volume"] < 0).any()):
        raise ValueError("가격 또는 거래량에 결측값·비정상 값이 있습니다.")
    integral = prices.eq(np.floor(prices)).all(axis=1)
    tolerance = np.minimum(np.where(integral, 1., .01), prices.min(axis=1) * .001)
    body_high = out[['Open', 'Close']].max(axis=1)
    body_low = out[['Open', 'Close']].min(axis=1)
    high_gap = body_high - out['High']
    low_gap = out['Low'] - body_low
    if ((high_gap > tolerance + 1e-9).any() or (low_gap > tolerance + 1e-9).any()
            or (out['High'] < out['Low']).any()):
        raise ValueError("고가·저가와 시가·종가의 차이가 허용 반올림 범위를 초과했습니다.")
    adjusted = (high_gap > 0) | (low_gap > 0)
    out['High'] = np.maximum(out['High'], body_high)
    out['Low'] = np.minimum(out['Low'], body_low)
    out.attrs['rounding_adjusted_bars'] = int(df.attrs.get('rounding_adjusted_bars', 0)) + int(adjusted.sum())
    out.attrs['suspended_bars'] = int(df.attrs.get('suspended_bars', 0)) + int(suspended.sum())
    return out


def prepare_setup_data(df):
    out = normalize_price_data(df)
    close = out["Close"]
    for period in (5, 20, 60, 200):
        out[f"MA{period}"] = close.rolling(period).mean()
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    valid_rsi = avg_gain.notna() & avg_loss.notna()
    rsi = 100 - 100 / (1 + avg_gain / (avg_loss + 1e-10))
    out["RSI"] = rsi.mask(valid_rsi & (avg_gain == 0) & (avg_loss == 0), 50.)
    tr = pd.concat([
        out["High"] - out["Low"],
        (out["High"] - close.shift(1)).abs(),
        (out["Low"] - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    out["ATR"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    out["OBV"] = (np.sign(delta).fillna(0) * out["Volume"]).cumsum()
    out["OBV_MA10"] = out["OBV"].rolling(10).mean()
    std = close.rolling(20).std()
    out["BB_Upper"] = out["MA20"] + 2 * std
    out["BB_Lower"] = out["MA20"] - 2 * std
    out["BBW"] = 4 * std / (out["MA20"] + 1e-10) * 100
    out["Prior_Vol20"] = out["Volume"].shift(1).rolling(20).mean()
    out["Prior_Vol5"] = out["Volume"].shift(1).rolling(5).mean()
    return out


def detect_falling_knife_series(d, is_short_term=True, vol_ratio_override=None):
    """Detect panic selling / falling knife across daily or weekly timeframes."""
    c, o, v = d["Close"], d["Open"], d["Volume"]
    prev_c = c.shift(1)
    drop_1 = (1 - c / prev_c) * 100
    intraday_drop = (1 - c / o) * 100
    drop_3 = (1 - c / c.shift(3)) * 100
    vol_base = d["Prior_Vol20"].fillna(d["Prior_Vol5"])
    vol_ratio = pd.Series(np.where(vol_base > 0, (v / vol_base) * 100, np.nan), index=d.index, dtype=float)
    if vol_ratio_override is not None and len(vol_ratio) > 0:
        vol_ratio.iloc[-1] = vol_ratio_override
    prev_atr = d["ATR"].shift(1)
    atr_drop = pd.Series(np.where((prev_atr > 0) & prev_atr.notna(), (prev_c - c) / prev_atr, 0.0), index=d.index, dtype=float)
    if is_short_term:
        abs_hard, abs_vol, cum3_hard, intraday_hard, atr_mult, atr_floor = 10.0, 7.0, 15.0, 9.0, 3.5, 4.0
    else:
        abs_hard, abs_vol, cum3_hard, intraday_hard, atr_mult, atr_floor = 15.0, 11.0, 22.0, 13.0, 3.5, 7.0
    fk = (
        (drop_1 >= abs_hard)
        | ((drop_1 >= abs_vol) & (vol_ratio >= 120))
        | (intraday_drop >= intraday_hard)
        | ((drop_3 >= cum3_hard) & (drop_1 >= 3.0))
        | ((atr_drop >= atr_mult) & (drop_1 >= atr_floor) & (vol_ratio >= 120))
    )
    return fk.fillna(False).astype(bool)


def is_falling_knife_latest(df, is_short_term=True, vol_ratio_override=None):
    if len(df) < 2:
        return False
    d = prepare_setup_data(df)
    fk = detect_falling_knife_series(d, is_short_term=is_short_term, vol_ratio_override=vol_ratio_override)
    return bool(fk.iloc[-1])


def bullish_divergence_at(df, i):
    """Compare confirmed or rebounding swing low against a separated prior swing low."""
    if i < 29:
        return False
    lows = df["Low"]
    closes = df["Close"]
    opens = df["Open"]
    highs = df["High"]

    if float(lows.iloc[i - 1]) <= float(lows.iloc[i - 2]) and float(lows.iloc[i - 1]) < float(lows.iloc[i]) and float(closes.iloc[i]) >= float(closes.iloc[i - 1]):
        r_idx = i - 1
    else:
        bar_span = float(highs.iloc[i]) - float(lows.iloc[i])
        is_rebound_pin = (
            float(lows.iloc[i]) < float(lows.iloc[i - 1])
            and float(closes.iloc[i]) > float(opens.iloc[i])
            and bar_span > 0
            and (float(closes.iloc[i]) - float(lows.iloc[i])) / bar_span >= 0.5
        )
        if not is_rebound_pin:
            return False
        r_idx = i

    past_start = max(0, i - 30)
    past_end = r_idx - 4
    if past_end <= past_start:
        return False
    past = df.iloc[past_start:past_end]
    p_rel = int(np.argmin(past["Low"].to_numpy()))
    p_idx = past_start + p_rel
    p = df.iloc[p_idx]
    r = df.iloc[r_idx]

    intervening_high = float(highs.iloc[p_idx + 1 : r_idx].max())
    if intervening_high <= max(float(p["Low"]), float(r["Low"])):
        return False

    if pd.isna(p["RSI"]) or pd.isna(r["RSI"]):
        return False
    if float(p["RSI"]) > 45.0:
        return False
    if float(r["Low"]) > float(p["Low"]):
        return False

    rsi_div = float(r["RSI"]) >= float(p["RSI"]) + 3.0
    obv_div = (
        float(r["OBV"]) > float(p["OBV"])
        and float(r["RSI"]) >= float(p["RSI"]) - 1.0
        and float(r["RSI"]) <= 50.0
        and float(closes.iloc[i]) >= float(opens.iloc[i])
    )
    return bool(rsi_div or obv_div)


def detect_bullish_divergence(df):
    if len(df) < 30:
        return False
    data = prepare_setup_data(df)
    return bullish_divergence_at(data, len(data)-1)


def build_setup_signals(df, is_short_term=True):
    d = prepare_setup_data(df)
    o, h, l, c, v = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    bullish = c > o
    body, span = (c - o).abs(), h - l
    close_pos = (c - l) / (span + 1e-10)
    strong_close = (span > 0) & (close_pos >= 0.5)
    volume_breakout = (d["Prior_Vol20"] > 0) & (v >= 1.5 * d["Prior_Vol20"])
    # Exclude zero-volume suspended bars so 0-BBW cannot freeze future squeezes.
    bbw_active = d["BBW"].where(v > 0)
    bbw_q15 = bbw_active.rolling(120, min_periods=120).quantile(0.15)
    squeeze = (v > 0) & (d["BBW"] <= bbw_q15 * 1.05)
    recent_squeeze = squeeze.shift(1).rolling(5, min_periods=1).max().eq(1)
    prior_high = h.shift(1).rolling(20).max()
    prior_low = l.shift(1).rolling(20).min()
    box_cap = (d["ATR"] / c * 5.0).clip(lower=0.10, upper=0.18).fillna(0.10)
    box = (prior_high / prior_low - 1) <= box_cap
    near200 = l.div(d["MA200"]).between(.97, 1.04)
    cross5 = ((c.shift(1) <= d["MA5"].shift(1)) & (c > d["MA5"])) | ((l <= d["MA5"]) & (c > d["MA5"]))

    pullback_prev = (c.shift(1) <= d["MA20"].shift(1)) | (c.shift(1) < c.shift(6))
    min_body = d["ATR"].isna() | (body >= d["ATR"] * 0.4)
    min_span = d["ATR"].isna() | (span >= d["ATR"] * 0.5)
    vol_ok = d["Prior_Vol20"].isna() | (d["Prior_Vol20"] <= 0) | (v >= d["Prior_Vol20"] * 0.8)

    signals = pd.DataFrame(index=d.index)
    signals["BULLISH_DIVERGENCE"] = [bullish_divergence_at(d, i) for i in range(len(d))]
    signals["BOLLINGER_SQUEEZE_BREAKOUT"] = recent_squeeze & volume_breakout & bullish & strong_close & (c > d["BB_Upper"]) & (c.shift(1) <= d["BB_Upper"].shift(1))
    signals["BULLISH_ENGULFING"] = (c.shift(1) < o.shift(1)) & bullish & (o <= c.shift(1)) & (c >= o.shift(1)) & (body >= body.shift(1)) & pullback_prev & min_body & vol_ok
    pullback = (c <= d["MA20"]) | (c < c.shift(5))
    signals["HAMMER_BOTTOM"] = (span > 0) & (body <= span * .35) & (pd.concat([o, c], axis=1).min(axis=1) - l >= span * .5) & (h - pd.concat([o, c], axis=1).max(axis=1) <= span * .15) & pullback & min_span
    signals["MA200_PULLBACK"] = (d["MA200"] > d["MA200"].shift(10)) & (c >= d["MA200"]) & (near200 | near200.shift(1).eq(True)) & bullish & cross5 & vol_ok
    signals["BOX_BREAKOUT"] = box & volume_breakout & bullish & strong_close & (c > prior_high)

    falling_knife = detect_falling_knife_series(d, is_short_term=is_short_term)
    signals.loc[falling_knife | (v <= 0), :] = False
    signals.iloc[:20, :] = False
    return signals.fillna(False).astype(bool)


def current_setups(df, is_short_term=True):
    if len(df) < 21:
        return []
    last = build_setup_signals(df, is_short_term=is_short_term).iloc[-1]
    return [key for key in SETUP_NAMES if last[key]]
