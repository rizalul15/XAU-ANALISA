import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Analisa XAU/USD Multi-Interval",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @media (max-width: 768px) {
        [data-testid="stMetricValue"] {
            font-size: 1.15rem !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.75rem !important;
        }
        .block-container {
            padding-top: 1.5rem !important;
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

INTERVAL_OPTIONS = ["1m", "2m", "5m", "15m", "30m", "1h", "1d", "1wk", "1mo"]
PERIOD_OPTIONS = ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "max"]
LONG_PERIODS = {"3mo", "6mo", "1y", "2y", "5y", "max"}

ACCOUNT_TYPES = {
    "Standard (1.00 lot = $100 per $1 gerak)": 100.0,
    "Mini / Cent-like (1.00 lot = $10 per $1 gerak)": 10.0,
    "Micro (1.00 lot = $1 per $1 gerak)": 1.0,
}


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def compute_macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line - signal_line


def compute_classic_pivots(high: float, low: float, close: float) -> dict[str, float]:
    pp = (high + low + close) / 3.0
    r1 = (2.0 * pp) - low
    s1 = (2.0 * pp) - high
    r2 = pp + (high - low)
    s2 = pp - (high - low)
    return {"PP": pp, "R1": r1, "R2": r2, "S1": s1, "S2": s2}


def normalize_period_for_interval(interval: str, period: str) -> tuple[str, str | None]:
    if interval == "1m" and period not in {"1d", "5d"}:
        return "5d", "Interval 1m dibatasi ke '5d' agar data menit dapat diambil."
    if interval in {"2m", "5m", "15m", "30m"} and period in LONG_PERIODS:
        return "1mo", f"Interval {interval} dibatasi ke '1mo' (batas intraday maksimal ~60 hari)."
    if interval == "1h" and period in {"5y", "max"}:
        return "2y", "Interval 1h dibatasi ke '2y' (batas histori 1h maksimal ~730 hari)."
    return period, None


def to_wib_index(idx: pd.Index) -> pd.Index:
    dt_idx = pd.to_datetime(idx)
    if dt_idx.tz is None:
        return dt_idx.tz_localize("UTC").tz_convert("Asia/Jakarta")
    return dt_idx.tz_convert("Asia/Jakarta")


@st.cache_data(ttl=120)
def load_data(ticker: str, interval: str, period: str) -> pd.DataFrame:
    raw = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
    df = raw[cols].copy().dropna(subset=["Close"])
    if df.empty:
        return pd.DataFrame()

    df.index = to_wib_index(df.index)
    df = df.sort_index()
    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA_200"] = df["Close"].ewm(span=200, adjust=False).mean()
    df["RSI_14"] = compute_rsi(df["Close"], 14)
    df["ATR_14"] = compute_atr(df, 14)
    df["MACD_Hist"] = compute_macd_hist(df["Close"])
    df["Candle_Range"] = df["High"] - df["Low"]
    df["Range_Pct"] = (df["Candle_Range"] / df["Low"].replace(0, np.nan)) * 100.0
    return df


def get_daily_pivot_reference(df_1d: pd.DataFrame, fallback_df: pd.DataFrame) -> tuple[dict[str, float], str]:
    if not df_1d.empty and len(df_1d) >= 2:
        ref = df_1d.iloc[-2]
        label = f"Harian Sebelumnya ({ref.name.strftime('%Y-%m-%d')})"
        return compute_classic_pivots(float(ref["High"]), float(ref["Low"]), float(ref["Close"])), label

    ref = fallback_df.iloc[-2] if len(fallback_df) > 1 else fallback_df.iloc[-1]
    return compute_classic_pivots(float(ref["High"]), float(ref["Low"]), float(ref["Close"])), "Candle Sebelumnya"


def analyze_bias(
    df: pd.DataFrame,
    pivots: dict[str, float],
    spike_mult: float = 1.25,
    use_closed_bar: bool = True,
) -> dict:
    eval_idx = -2 if (use_closed_bar and len(df) >= 3) else -1
    prev_idx = eval_idx - 1 if abs(eval_idx - 1) <= len(df) else eval_idx

    bar = df.iloc[eval_idx]
    prev_bar = df.iloc[prev_idx]
    live_bar = df.iloc[-1]

    ref_close = float(bar["Close"])
    live_close = float(live_bar["Close"])
    prev_close = float(prev_bar["Close"])

    ema20 = float(bar["EMA_20"])
    ema50 = float(bar["EMA_50"])
    ema200 = float(bar["EMA_200"]) if len(df) >= 200 else ema50
    rsi = float(bar["RSI_14"])
    macd_hist = float(bar["MACD_Hist"])
    prev_macd_hist = float(prev_bar["MACD_Hist"])

    atr = float(bar["ATR_14"]) if pd.notna(bar["ATR_14"]) else float(bar["High"] - bar["Low"])
    candle_range = float(live_bar["High"] - live_bar["Low"])
    atr_ratio = candle_range / max(atr, 1e-6)

    if atr_ratio >= spike_mult:
        vol_status = "LONJAKAN TINGGI"
    elif atr_ratio >= 0.85:
        vol_status = "NORMAL / AKTIF"
    else:
        vol_status = "TENANG / RENDAH"

    score = 0.0
    reasons: list[str] = []

    if ref_close > ema20 > ema50:
        score += 2.0
        reasons.append("Struktur bullish: Close > EMA 20 > EMA 50")
    elif ref_close < ema20 < ema50:
        score -= 2.0
        reasons.append("Struktur bearish: Close < EMA 20 < EMA 50")
    else:
        pts = (1.0 if ref_close > ema20 else -1.0) + (0.5 if ema20 > ema50 else -0.5)
        score += pts
        reasons.append(f"Struktur campuran (Close={ref_close:.2f}, EMA20={ema20:.2f}, EMA50={ema50:.2f})")

    if len(df) >= 200:
        if ref_close > ema200:
            score += 1.0
            reasons.append(f"Close di atas EMA 200 ({ema200:.2f}) -> bias jangka panjang mendukung BUY")
        else:
            score -= 1.0
            reasons.append(f"Close di bawah EMA 200 ({ema200:.2f}) -> bias jangka panjang mendukung SELL")

    if 52.0 <= rsi <= 72.0:
        score += 1.5
        reasons.append(f"RSI 14 di {rsi:.1f} (momentum bullish sehat)")
    elif rsi > 72.0:
        score += 0.5
        reasons.append(f"RSI 14 di {rsi:.1f} (overbought; rawan koreksi/pullback)")
    elif 28.0 <= rsi <= 48.0:
        score -= 1.5
        reasons.append(f"RSI 14 di {rsi:.1f} (momentum bearish sehat)")
    elif rsi < 28.0:
        score -= 0.5
        reasons.append(f"RSI 14 di {rsi:.1f} (oversold; rawan rebound teknis)")
    else:
        reasons.append(f"RSI 14 di {rsi:.1f} (area netral 48-52)")

    if macd_hist > 0 and macd_hist >= prev_macd_hist:
        score += 1.5
        reasons.append(f"MACD Histogram positif & menguat ({macd_hist:+.3f})")
    elif macd_hist < 0 and macd_hist <= prev_macd_hist:
        score -= 1.5
        reasons.append(f"MACD Histogram negatif & melemah ({macd_hist:+.3f})")
    elif macd_hist > 0:
        score += 0.5
        reasons.append(f"MACD Histogram positif namun melambat ({macd_hist:+.3f})")
    else:
        score -= 0.5
        reasons.append(f"MACD Histogram negatif namun menyempit ({macd_hist:+.3f})")

    if ref_close > pivots["R2"]:
        breakout = "BREAKOUT ATAS R2"
        score += 1.5
        reasons.append(f"Close ({ref_close:.2f}) menembus R2 ({pivots['R2']:.2f})")
    elif ref_close > pivots["R1"]:
        breakout = "BREAKOUT ATAS R1"
        score += 1.0
        reasons.append(f"Close ({ref_close:.2f}) berada di atas R1 ({pivots['R1']:.2f})")
    elif ref_close < pivots["S2"]:
        breakout = "BREAKDOWN BAWAH S2"
        score -= 1.5
        reasons.append(f"Close ({ref_close:.2f}) menembus S2 ({pivots['S2']:.2f})")
    elif ref_close < pivots["S1"]:
        breakout = "BREAKDOWN BAWAH S1"
        score -= 1.0
        reasons.append(f"Close ({ref_close:.2f}) berada di bawah S1 ({pivots['S1']:.2f})")
    else:
        breakout = "DALAM RANGE PIVOT (S1–R1)"
        reasons.append(f"Close ({ref_close:.2f}) berada di antara S1 ({pivots['S1']:.2f}) dan R1 ({pivots['R1']:.2f})")

    reasons.append(
        f"Range candle berjalan {candle_range:.2f} ({atr_ratio:.2f}x ATR) -> {vol_status}"
    )

    score = round(score, 2)
    if score >= 3.0:
        bias = "BUY"
    elif score <= -3.0:
        bias = "SELL"
    else:
        bias = "NETRAL / WAIT"

    return {
        "bias": bias,
        "breakout": breakout,
        "score": score,
        "eval_time": bar.name.strftime("%Y-%m-%d %H:%M WIB"),
        "live_time": live_bar.name.strftime("%Y-%m-%d %H:%M WIB"),
        "close": live_close,
        "ref_close": ref_close,
        "change": live_close - prev_close,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "rsi": rsi,
        "macd_hist": macd_hist,
        "atr": atr,
        "candle_range": candle_range,
        "atr_ratio": atr_ratio,
        "vol_status": vol_status,
        "upper_proj": live_close + atr,
        "lower_proj": live_close - atr,
        "pivots": pivots,
        "reasons": reasons,
    }


st.title("Analisa XAU/USD")
st.caption(
    "Analisa teknikal berbasis data historis (tidak termasuk jadwal berita/data ekonomi AS otomatis). Bukan saran finansial."
)

with st.sidebar:
    st.header("Pengaturan Data")
    ticker = st.selectbox(
        "Sumber Data / Ticker",
        options=["GC=F", "XAUUSD=X"],
        index=0,
        help="GC=F (Gold Futures) umumnya lebih stabil dibanding XAUUSD=X di Yahoo Finance.",
    )
    interval = st.selectbox(
        "Interval / Timeframe",
        options=INTERVAL_OPTIONS,
        index=INTERVAL_OPTIONS.index("1d"),
    )
    period = st.selectbox(
        "Periode Histori",
        options=PERIOD_OPTIONS,
        index=PERIOD_OPTIONS.index("1y"),
    )
    use_closed_bar = st.checkbox(
        "Evaluasi sinyal dari candle tertutup terakhir",
        value=True,
        help="Mengurangi sinyal palsu akibat pergerakan candle yang belum selesai.",
    )
    candles_shown = st.slider("Jumlah Candle Awal di Grafik", min_value=30, max_value=1000, value=120, step=25)
    spike_mult = st.slider(
        "Ambang Deteksi Lonjakan Volatilitas (x ATR)",
        min_value=1.0,
        max_value=2.5,
        value=1.25,
        step=0.05,
    )

    if st.button("Refresh Data"):
        st.cache_data.clear()

    st.divider()
    st.header("Kalkulator Risiko (Berbasis ATR)")
    balance = st.number_input("Saldo Akun (USD)", min_value=1.0, value=1000.0, step=10.0)
    risk_pct = st.slider("Risiko per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
    atr_mult = st.slider("Jarak Stop Loss (x ATR)", min_value=0.25, max_value=2.0, value=0.5, step=0.25)
    rr_mult = st.slider("Target Take Profit (x Jarak SL)", min_value=1.0, max_value=4.0, value=1.5, step=0.25)
    account_preset = st.selectbox("Jenis Kontrak / Nilai per 1.00 Lot", options=list(ACCOUNT_TYPES.keys()), index=0)
    contract_size = ACCOUNT_TYPES[account_preset]
    leverage = st.number_input("Leverage Akun (mis. 100, 500)", min_value=1, max_value=2000, value=500, step=50)

effective_period, notice = normalize_period_for_interval(interval, period)
if notice:
    st.info(notice)

df = load_data(ticker, interval, effective_period)

if df.empty:
    st.error("Data tidak ditemukan atau gagal diunduh. Coba ganti ticker (gunakan GC=F) atau ubah interval/periode.")
    st.stop()

df_1d = load_data(ticker, "1d", "1mo") if interval != "1d" else df
pivots, pivot_ref_label = get_daily_pivot_reference(df_1d, df)
res = analyze_bias(df, pivots=pivots, spike_mult=spike_mult, use_closed_bar=use_closed_bar)

daily_bias_text = "Aktif di 1d"
if interval != "1d" and not df_1d.empty:
    piv_1d, _ = get_daily_pivot_reference(df_1d, df_1d)
    res_1d = analyze_bias(df_1d, pivots=piv_1d, spike_mult=spike_mult, use_closed_bar=use_closed_bar)
    daily_bias_text = f"{res_1d['bias']} (Skor {res_1d['score']:+.1f})"

risk_usd = balance * (risk_pct / 100.0)
sl_distance = max(res["atr"] * atr_mult, 0.01)
tp_distance = sl_distance * rr_mult
raw_lots = risk_usd / (sl_distance * contract_size)
rounded_lots = np.floor(raw_lots * 100.0) / 100.0
est_margin_usd = (rounded_lots * contract_size * res["close"]) / max(leverage, 1)

if res["bias"] == "BUY":
    sl_price = res["close"] - sl_distance
    tp_price = res["close"] + tp_distance
elif res["bias"] == "SELL":
    sl_price = res["close"] + sl_distance
    tp_price = res["close"] - tp_distance
else:
    sl_price = None
    tp_price = None

st.caption(
    f"**{ticker}** | **{interval}** ({effective_period}) | Acuan: **{res['eval_time']}** | Bias 1D: **{daily_bias_text}**"
)

if res["atr_ratio"] >= spike_mult:
    st.warning(
        f"Lonjakan Volatilitas: Rentang candle ({res['candle_range']:.2f}) mencapai "
        f"**{res['atr_ratio']:.2f}x ATR** (ambang {spike_mult:.2f}x ATR)."
    )

if est_margin_usd > balance:
    st.warning(
        f"Estimasi margin (~${est_margin_usd:.2f}) melebihi saldo (${balance:.2f})."
    )

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Bias", res["bias"], f"Skor: {res['score']:+.2f}")
col2.metric("Sinyal Pivot", res["breakout"])
col3.metric("Harga Terakhir", f"{res['close']:.2f}", f"{res['change']:+.2f}")
col4.metric("RSI (14)", f"{res['rsi']:.1f}", f"MACD: {res['macd_hist']:+.3f}")
col5.metric(f"ATR [{interval}]", f"{res['atr']:.2f}", f"{res['atr_ratio']:.2f}x ATR")

st.subheader("Proyeksi & EMA")
c_low, c_mid, c_high = st.columns(3)
c_low.info(f"Bawah (-1 ATR): **{res['lower_proj']:.2f}**")
c_mid.warning(f"EMA 20/50/200: **{res['ema20']:.2f}** / **{res['ema50']:.2f}** / **{res['ema200']:.2f}**")
c_high.success(f"Atas (+1 ATR): **{res['upper_proj']:.2f}**")

st.subheader(f"Pivot Point ({pivot_ref_label})")
piv = res["pivots"]
p1, p2, p3, p4, p5 = st.columns(5)
p1.metric("S2", f"{piv['S2']:.2f}")
p2.metric("S1", f"{piv['S1']:.2f}")
p3.metric("PP", f"{piv['PP']:.2f}")
p4.metric("R1", f"{piv['R1']:.2f}")
p5.metric("R2", f"{piv['R2']:.2f}")

st.subheader("Manajemen Risiko")
r1_col, r2_col, r3_col, r4_col = st.columns(4)
r1_col.metric("Risiko", f"${risk_usd:.2f}")
r2_col.metric(f"SL ({atr_mult}x ATR)", f"${sl_distance:.2f}")
r3_col.metric("Lot", f"{rounded_lots:.2f}", f"Raw: {raw_lots:.4f}")
r4_col.metric("Est. Margin", f"${est_margin_usd:.2f}")

if sl_price is not None and tp_price is not None:
    st.info(
        f"Acuan ({res['bias']}): Entry ~**{res['close']:.2f}** | "
        f"SL ~**{sl_price:.2f}** | TP (1:{rr_mult:.2f}) ~**{tp_price:.2f}**"
    )

with st.expander("Alasan Indikator & Checklist Risiko"):
    for r in res["reasons"]:
        st.write(f"- {r}")
    st.divider()
    st.write("- Cek jadwal rilis data ekonomi AS (CPI, NFP, FOMC) secara manual sebelum entry.")

st.subheader(f"Grafik ({interval})")
ctrl1, ctrl2, ctrl3 = st.columns(3)
with ctrl1:
    show_pivots_on_chart = st.checkbox("Pivot (PP, R1, S1)", value=True)
with ctrl2:
    show_ema200_on_chart = st.checkbox("EMA 200", value=True)
with ctrl3:
    show_last_price_line = st.checkbox("Harga Terakhir", value=True)

fig = go.Figure()
fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="XAU/USD",
    )
)
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EMA_20"],
        mode="lines",
        name="EMA 20",
        line=dict(color="#f59e0b", width=1.8),
    )
)
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EMA_50"],
        mode="lines",
        name="EMA 50",
        line=dict(color="#3b82f6", width=1.8),
    )
)
if show_ema200_on_chart and len(df) >= 50:
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["EMA_200"],
            mode="lines",
            name="EMA 200",
            line=dict(color="#ec4899", width=1.6),
        )
    )

if show_pivots_on_chart:
    for level_name, color in [("R1", "#ef4444"), ("PP", "#a855f7"), ("S1", "#22c55e")]:
        val = piv[level_name]
        fig.add_hline(
            y=val,
            line_dash="dot",
            line_color=color,
            line_width=1.2,
            annotation_text=f"{level_name}: {val:.2f}",
            annotation_position="top left",
        )

if show_last_price_line:
    fig.add_hline(
        y=res["close"],
        line_dash="dash",
        line_color="#e5e7eb",
        line_width=1.1,
        annotation_text=f"Last: {res['close']:.2f}",
        annotation_position="bottom right",
    )

if len(df) > candles_shown:
    x_start = df.index[-candles_shown]
    x_end = df.index[-1]
    visible_slice = df.tail(candles_shown)
    y_min = float(visible_slice["Low"].min())
    y_max = float(visible_slice["High"].max())
    pad = max((y_max - y_min) * 0.05, 0.5)
    xaxis_cfg = dict(range=[x_start, x_end], rangeslider=dict(visible=False))
    yaxis_cfg = dict(range=[y_min - pad, y_max + pad], fixedrange=False)
else:
    xaxis_cfg = dict(rangeslider=dict(visible=False))
    yaxis_cfg = dict(fixedrange=False)

fig.update_layout(
    template="plotly_dark",
    dragmode="pan",
    xaxis=xaxis_cfg,
    yaxis=yaxis_cfg,
    height=380,
    margin=dict(l=6, r=6, t=28, b=8),
    hovermode="x unified",
)

st.plotly_chart(
    fig,
    use_container_width=True,
    config={
        "scrollZoom": True,
        "displaylogo": False,
        "displayModeBar": False,
    },
)

with st.expander("Data Terbaru"):
    display_cols = ["Open", "High", "Low", "Close", "EMA_20", "EMA_50", "EMA_200", "RSI_14", "MACD_Hist", "ATR_14"]
    st.dataframe(df[display_cols].tail(20).sort_index(ascending=False).round(2), use_container_width=True)
