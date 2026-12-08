import streamlit as st
import pandas as pd
import numpy as np
import ccxt
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks
from scipy import sparse
from scipy.sparse.linalg import spsolve
from datetime import datetime, timezone, timedelta, time as dt_time
import time

# ----------------- Seiten-Konfiguration -----------------
st.set_page_config(
    page_title="Cycle Scanner Pro (Krypto & Aktien)",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Cycle Scanner Pro: Goertzel, Bartels-Signifikanztest & Dynamischer cRSI")
st.caption(
    "Krypto (Kraken) & Aktien/Indizes (Yahoo Finance) | Intraday (1m–4h) bis Makro (1M) | "
    "Goertzel-Algorithmus + Bartels-Echtheitstest + Dynamischer cRSI."
)

@st.cache_resource
def get_exchange():
    return ccxt.kraken({'enableRateLimit': True})

exchange = get_exchange()

# Timeframe-Konfiguration für Krypto (Kraken) & Aktien (Yahoo Finance)
TF_CONFIG = {
    "1m":  {"ccxt_tf": "1m",  "ccxt_res": None,  "yf_tf": "1m",  "yf_per": "7d",   "yf_res": None,  "hours": 1/60},
    "5m":  {"ccxt_tf": "5m",  "ccxt_res": None,  "yf_tf": "5m",  "yf_per": "60d",  "yf_res": None,  "hours": 5/60},
    "15m": {"ccxt_tf": "15m", "ccxt_res": None,  "yf_tf": "15m", "yf_per": "60d",  "yf_res": None,  "hours": 0.25},
    "30m": {"ccxt_tf": "30m", "ccxt_res": None,  "yf_tf": "30m", "yf_per": "60d",  "yf_res": None,  "hours": 0.5},
    "1h":  {"ccxt_tf": "1h",  "ccxt_res": None,  "yf_tf": "1h",  "yf_per": "730d", "yf_res": None,  "hours": 1.0},
    "2h":  {"ccxt_tf": "1h",  "ccxt_res": "2h",  "yf_tf": "1h",  "yf_per": "730d", "yf_res": "2h",  "hours": 2.0},
    "4h":  {"ccxt_tf": "4h",  "ccxt_res": None,  "yf_tf": "1h",  "yf_per": "730d", "yf_res": "4h",  "hours": 4.0},
    "1d":  {"ccxt_tf": "1d",  "ccxt_res": None,  "yf_tf": "1d",  "yf_per": "5y",   "yf_res": None,  "hours": 24.0},
    "2d":  {"ccxt_tf": "1d",  "ccxt_res": "2D",  "yf_tf": "1d",  "yf_per": "5y",   "yf_res": "2D",  "hours": 48.0},
    "3d":  {"ccxt_tf": "1d",  "ccxt_res": "3D",  "yf_tf": "1d",  "yf_per": "10y",  "yf_res": "3D",  "hours": 72.0},
    "1w":  {"ccxt_tf": "1w",  "ccxt_res": None,  "yf_tf": "1wk", "yf_per": "10y",  "yf_res": None,  "hours": 168.0},
    "2w":  {"ccxt_tf": "1w",  "ccxt_res": "2W",  "yf_tf": "1wk", "yf_per": "max",  "yf_res": "2W",  "hours": 336.0},
    "1M":  {"ccxt_tf": "1d",  "ccxt_res": "ME",  "yf_tf": "1mo", "yf_per": "max",  "yf_res": None,  "hours": 720.0}
}

ALL_COINS = [
    "BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LINK", "NEAR",
    "SUI", "APT", "LTC", "BCH", "UNI", "ATOM", "ARB", "OP", "FIL", "INJ",
    "TIA", "RUNE", "AAVE", "SEI", "RENDER", "ICP", "PEPE"
]

ALL_STOCKS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "NFLX", "PLTR",
    "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "MBG.DE", "RHM.DE",
    "^GSPC", "^NDX", "^GDAXI", "GC=F"
]

# ----------------- Sidebar / Parameter -----------------
with st.sidebar:
    st.header("⏳ 1. Prüfzeitpunkt (Replay)")
    eval_mode = st.radio(
        "Berechnungs-Stichtag wählen:",
        options=[
            "🔴 Live (Aktuelle Echtzeit)",
            "⏪ Vor X Tagen / Stunden",
            "📅 Exaktes Datum & Uhrzeit"
        ],
        index=0,
        help="Alle Daten NACH diesem Zeitpunkt werden ausgeblendet und dienen als echter Realitäts-Check."
    )

    now_utc = datetime.now(timezone.utc)
    if eval_mode == "🔴 Live (Aktuelle Echtzeit)":
        cutoff_dt = now_utc
        is_replay_mode = False
    elif eval_mode == "⏪ Vor X Tagen / Stunden":
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            days_ago = st.number_input("Tage zurück", min_value=0, max_value=1800, value=14, step=1)
        with col_r2:
            hours_ago = st.number_input("Stunden zurück", min_value=0, max_value=23, value=0, step=1)
        cutoff_dt = now_utc - timedelta(days=int(days_ago), hours=int(hours_ago))
        is_replay_mode = (days_ago > 0 or hours_ago > 0)
    else:
        default_d = (now_utc - timedelta(days=14)).date()
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            custom_d = st.date_input("Prüf-Datum", value=default_d)
        with col_d2:
            custom_t = st.time_input("Uhrzeit (UTC)", value=dt_time(0, 0), step=3600)
        cutoff_dt = pd.to_datetime(datetime.combine(custom_d, custom_t)).tz_localize('UTC')
        is_replay_mode = True

    st.caption(f"📌 **Aktiver Stichtag:** `{cutoff_dt.strftime('%d.%m.%Y %H:%M UTC')}`")

    st.markdown("---")
    st.header("⚙️ 2. Markt & Datenfenster")
    market_type = st.radio(
        "Asset-Klasse:",
        options=["🪙 Krypto (Kraken)", "📈 Aktien & Indizes (Yahoo)"],
        index=0
    )
    is_stock = market_type.startswith("📈")

    if is_stock:
        preset_stock = st.selectbox("Aktie / Index wählen", options=ALL_STOCKS, index=0)
        custom_ticker = st.text_input(
            "Oder eigener Ticker (z. B. BMW.DE, SPY, EURUSD=X)",
            value="",
            help="Wenn ausgefüllt, wird dieser Ticker statt der Auswahl oben verwendet."
        ).strip().upper()
        selected_asset = custom_ticker if custom_ticker else preset_stock
    else:
        selected_asset = st.selectbox("Coin wählen", options=ALL_COINS, index=0)

    tf_list = list(TF_CONFIG.keys())
    tf_choice = st.selectbox("Timeframe (Intraday bis 1 Monat)", options=tf_list, index=tf_list.index("1d"))

    lookback_bars = st.slider(
        "Analyse-Fenster (Kerzen)",
        min_value=60, max_value=400, value=200, step=20,
        help="Für den Bartels-Test werden mindestens 3 volle Durchläufe des gesuchten Zyklus benötigt. Bei 1M ggf. auf 80-120 stellen."
    )

    st.markdown("---")
    st.subheader("🔬 3. Goertzel & Bartels-Filter")
    min_period = st.number_input("Min. Zykluslänge (Kerzen)", min_value=6, max_value=30, value=10, step=1)
    max_period = st.number_input("Max. Zykluslänge (Kerzen)", min_value=20, max_value=120, value=60, step=5)
    bartels_threshold = st.slider(
        "Min. Bartels-Echtheit (%)",
        min_value=50, max_value=95, value=75, step=5,
        help="Nur Zyklen über diesem statistischen Echtheitswert werden als echte Marktzyklen akzeptiert."
    )
    max_composite_cycles = st.slider(
        "Max. kombinierte echte Zyklen",
        min_value=1, max_value=4, value=2, step=1
    )
    hp_lambda = st.select_slider(
        "HP-Filter Glättung (Trend-Steifheit)",
        options=[100, 400, 1600, 6400, 14400],
        value=1600
    )
    forecast_bars = st.slider("Projektions-Horizont (Kerzen)", min_value=10, max_value=60, value=25, step=5)

    st.button("🔄 Analyse aktualisieren", use_container_width=True)

# ----------------- Daten abrufen (Krypto & Aktien) -----------------
def resample_ohlcv(df, rule):
    if not rule:
        return df
    return df.resample(rule).agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()

@st.cache_data(ttl=180)
def fetch_candles(asset, tf_key, stock_mode=False):
    cfg = TF_CONFIG[tf_key]

    if stock_mode:
        try:
            df = yf.download(
                asset,
                period=cfg["yf_per"],
                interval=cfg["yf_tf"],
                progress=False,
                auto_adjust=True
            )
            if df is None or df.empty:
                return None

            # MultiIndex-Spalten (neuere yfinance-Versionen) abflachen
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
            if df.index.tz is None:
                df.index = df.index.tz_localize('UTC')
            else:
                df.index = df.index.tz_convert('UTC')

            df = resample_ohlcv(df, cfg["yf_res"])
            return df if len(df) >= 35 else None
        except Exception:
            return None
    else:
        try:
            symbol = f"{asset}/USD"
            # Für 1M auf Krypto holen wir möglichst viele Tageskerzen (Kraken liefert bis 720)
            limit = 720
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=cfg["ccxt_tf"], limit=limit)
            if not ohlcv or len(ohlcv) < 35:
                return None

            cols = ['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']
            df = pd.DataFrame(ohlcv, columns=cols)
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
            df.set_index('timestamp', inplace=True)

            df = resample_ohlcv(df, cfg["ccxt_res"])
            return df if len(df) >= 24 else None
        except Exception:
            return None

# ----------------- 1. Hodrick-Prescott-Filter -----------------
def hp_filter_detrend(prices, lamb=1600.0):
    y = np.log(np.maximum(prices, 1e-12))
    n = len(y)
    if n < 10:
        return y, np.zeros_like(y)

    diags = np.array([np.ones(n - 2), -2.0 * np.ones(n - 2), np.ones(n - 2)])
    D = sparse.spdiags(diags, [0, 1, 2], n - 2, n, format="csc")
    I = sparse.eye(n, format="csc")
    trend = spsolve(I + lamb * (D.T @ D), y)
    cycle = y - trend
    return trend, cycle

# ----------------- 2. Goertzel-Algorithmus -----------------
def goertzel_single_period(series, period):
    n = len(series)
    k_cycles = int(n // period)
    if k_cycles < 2:
        return 0.0, 0.0, 0.0

    use_len = int(round(k_cycles * period))
    x = series[-use_len:]

    omega = 2.0 * np.pi / period
    coeff = 2.0 * np.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0

    for val in x:
        s = val + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s

    real = s_prev - s_prev2 * np.cos(omega)
    imag = s_prev2 * np.sin(omega)

    amp = (2.0 / use_len) * np.sqrt(real**2 + imag**2)
    phase_end = np.arctan2(imag, real)
    power = amp**2
    return float(amp), float(phase_end), float(power)

# ----------------- 3. Bartels-Signifikanztest -----------------
def bartels_genuineness_test(cycle_series, period, max_cycles=6):
    p_int = int(round(period))
    n = len(cycle_series)
    m_avail = n // p_int
    M = min(m_avail, max_cycles)

    if M < 3:
        return 0.0, M

    a_list = []
    b_list = []
    t = np.arange(p_int, dtype=float)
    cos_vec = np.cos(2.0 * np.pi * t / period)
    sin_vec = np.sin(2.0 * np.pi * t / period)

    for m in range(M):
        end_idx = n - m * p_int
        start_idx = end_idx - p_int
        seg = cycle_series[start_idx:end_idx]
        seg = seg - np.mean(seg)

        a_m = (2.0 / p_int) * float(np.dot(seg, cos_vec))
        b_m = (2.0 / p_int) * float(np.dot(seg, sin_vec))
        a_list.append(a_m)
        b_list.append(b_m)

    a_arr = np.array(a_list)
    b_arr = np.array(b_list)

    mean_a = float(np.mean(a_arr))
    mean_b = float(np.mean(b_arr))
    R_sq = mean_a**2 + mean_b**2

    mean_r_sq = float(np.mean(a_arr**2 + b_arr**2))
    if mean_r_sq < 1e-16:
        return 0.0, M

    bartels_ratio = (M * R_sq) / mean_r_sq
    p_random = float(np.exp(-bartels_ratio))
    genuineness_pct = (1.0 - p_random) * 100.0
    return round(genuineness_pct, 1), M

# ----------------- 4. Kompletter Cycle Scanner -----------------
def run_cycle_scanner(prices, min_p, max_p, hp_lamb=1600.0, bartels_min=75.0, max_comp=2):
    trend_log, cycle_series = hp_filter_detrend(prices, lamb=hp_lamb)
    n = len(cycle_series)
    eff_min_p = min(int(min_p), max(4, n // 5))
    eff_max_p = min(int(max_p), max(eff_min_p + 2, n // 3))

    periods = np.arange(eff_min_p, eff_max_p + 1)
    scan_results = []

    for p in periods:
        amp, phase_end, power = goertzel_single_period(cycle_series, float(p))
        bartels_pct, m_used = bartels_genuineness_test(cycle_series, float(p))
        strength = amp * (bartels_pct / 100.0)
        scan_results.append({
            "Periode": int(p),
            "Amplitude": amp,
            "Power": power,
            "Phase_End": phase_end,
            "Bartels (%)": bartels_pct,
            "Zyklen (M)": m_used,
            "Strength": strength
        })

    spec_df = pd.DataFrame(scan_results)

    peaks, _ = find_peaks(spec_df["Strength"].values, distance=3)
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(spec_df["Strength"].values))])

    peak_rows = spec_df.iloc[peaks].sort_values(by="Strength", ascending=False)

    genuine_cycles = []
    for _, row in peak_rows.iterrows():
        if row["Bartels (%)"] >= bartels_min:
            p_val = float(row["Periode"])
            if all(abs(p_val - g["Periode"]) / g["Periode"] > 0.20 for g in genuine_cycles):
                genuine_cycles.append(row.to_dict())
        if len(genuine_cycles) >= max_comp:
            break

    top_cycle = peak_rows.iloc[0].to_dict() if len(peak_rows) > 0 else spec_df.iloc[0].to_dict()

    return {
        "trend_log": trend_log,
        "cycle_series": cycle_series,
        "spec_df": spec_df,
        "genuine_cycles": genuine_cycles,
        "top_cycle": top_cycle,
        "has_genuine_cycle": len(genuine_cycles) > 0
    }

# ----------------- 5. Zyklus-Projektion & Dynamischer cRSI -----------------
def project_genuine_cycles(prices, scanner_res, forecast_n):
    N = len(prices)
    total_len = N + forecast_n
    t_rel = np.arange(-(N - 1), forecast_n + 1, dtype=float)

    active_list = scanner_res["genuine_cycles"] if scanner_res["has_genuine_cycle"] else [scanner_res["top_cycle"]]

    comp_wave = np.zeros(total_len)
    wave_dict = {}
    for cyc in active_list:
        p = float(cyc["Periode"])
        amp = float(cyc["Amplitude"])
        phase_end = float(cyc["Phase_End"])
        omega = 2.0 * np.pi / p

        wave = amp * np.cos(omega * t_rel + phase_end)
        label = f"Zyklus {int(p)}b (Bartels {cyc['Bartels (%)']:.0f}%)"
        wave_dict[label] = wave * 100.0
        comp_wave += wave

    trend_log = scanner_res["trend_log"]
    recent_slope = float(np.mean(np.diff(trend_log[-min(6, len(trend_log)):])))
    future_trend = trend_log[-1] + recent_slope * 0.4 * np.arange(1, forecast_n + 1)
    full_trend = np.concatenate([trend_log, future_trend])

    proj_log = full_trend + comp_wave
    gap = np.log(prices[-1]) - proj_log[N - 1]
    proj_log[N:] += gap
    proj_price = np.exp(proj_log)

    return proj_price, comp_wave * 100.0, wave_dict

def compute_cyclic_rsi(prices, dom_period):
    rsi_len = max(4, int(round(dom_period / 2.0)))
    s = pd.Series(prices)
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_len, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    crsi = rsi.ewm(span=3, adjust=False).mean().fillna(50.0)

    band_win = max(15, int(round(dom_period * 2)))
    upper_band = crsi.rolling(band_win, min_periods=8).quantile(0.85).bfill()
    lower_band = crsi.rolling(band_win, min_periods=8).quantile(0.15).bfill()

    return crsi.values, upper_band.values, lower_band.values, rsi_len

# ----------------- 6. Statistischer 20-Stichtage-Backtest -----------------
def run_bartels_backtest(df_full, lookback_n, eval_horizon, min_p, max_p, hp_lamb, bartels_min, max_comp, n_tests=20):
    prices_all = df_full['Close'].values
    times_all = df_full.index
    total_len = len(prices_all)

    eff_lb = min(lookback_n, max(35, total_len - eval_horizon - 10))
    max_end = total_len - eval_horizon
    min_start = eff_lb
    if max_end <= min_start + 3:
        return None

    indices = np.unique(np.linspace(min_start, max_end - 1, min(n_tests, max_end - min_start), dtype=int))
    rows = []

    for idx in indices:
        train_p = prices_all[idx - eff_lb : idx]
        actual_p = prices_all[idx : idx + eval_horizon]
        start_p = train_p[-1]
        cutoff_ts = times_all[idx - 1]

        res = run_cycle_scanner(train_p, min_p, max_p, hp_lamb=hp_lamb, bartels_min=bartels_min, max_comp=max_comp)
        _, comp_wave, _ = project_genuine_cycles(train_p, res, eval_horizon)

        wave_start = comp_wave[len(train_p) - 1]
        wave_end = comp_wave[len(train_p) + eval_horizon - 1]
        pred_dir = np.sign(wave_end - wave_start)

        real_ret = ((actual_p[-1] - start_p) / start_p) * 100.0
        real_dir = np.sign(real_ret)
        hit = (pred_dir == real_dir)

        best_b = res["genuine_cycles"][0]["Bartels (%)"] if res["has_genuine_cycle"] else res["top_cycle"]["Bartels (%)"]
        best_p = res["genuine_cycles"][0]["Periode"] if res["has_genuine_cycle"] else res["top_cycle"]["Periode"]

        rows.append({
            "Stichtag": cutoff_ts.strftime("%d.%m.%Y %H:%M"),
            "Dom. Zyklus": f"{int(best_p)}b",
            "Bartels (%)": best_b,
            "Status": "✅ Echter Zyklus" if res["has_genuine_cycle"] else "⛔ Rauschen",
            "Zyklus-Richtung": "▲ Long" if pred_dir > 0 else "▼ Short",
            "Realität (%)": round(real_ret, 2),
            "Treffer": "✅ Ja" if hit else "❌ Nein",
            "_hit": 1 if hit else 0,
            "_genuine": res["has_genuine_cycle"]
        })

    return pd.DataFrame(rows)

# ----------------- Hauptausführung -----------------
with st.spinner(f"Lade {selected_asset} ({tf_choice}) & berechne Goertzel + Bartels..."):
    df_raw_full = fetch_candles(selected_asset, tf_choice, stock_mode=is_stock)

if df_raw_full is None or len(df_raw_full) < 24:
    st.error(
        f"Nicht genügend Kurshistorie für `{selected_asset}` auf `{tf_choice}` verfügbar. "
        f"(Tipp: Bei Aktien auf `1m` liefert Yahoo nur 7 Tage; bei Krypto auf `1M` liefert Kraken max. ~24 Monate.)"
    )
    st.stop()

df_up_to_cutoff = df_raw_full[df_raw_full.index <= cutoff_dt].copy()
df_real_after = df_raw_full[df_raw_full.index > cutoff_dt].copy()

if len(df_up_to_cutoff) < 24:
    st.error("Bitte wähle einen späteren Prüfzeitpunkt (zu wenig Historie vor dem gewählten Stichtag).")
    st.stop()

eff_lookback = min(lookback_bars, len(df_up_to_cutoff))
df_analysis = df_up_to_cutoff.iloc[-eff_lookback:].copy()
prices = df_analysis['Close'].values
N = len(prices)
effective_cutoff_ts = df_analysis.index[-1]

scanner_res = run_cycle_scanner(
    prices, min_period, max_period,
    hp_lamb=hp_lambda, bartels_min=bartels_threshold, max_comp=max_composite_cycles
)

proj_price, comp_wave, wave_dict = project_genuine_cycles(prices, scanner_res, forecast_bars)
active_dom_p = scanner_res["genuine_cycles"][0]["Periode"] if scanner_res["has_genuine_cycle"] else scanner_res["top_cycle"]["Periode"]
active_bartels = scanner_res["genuine_cycles"][0]["Bartels (%)"] if scanner_res["has_genuine_cycle"] else scanner_res["top_cycle"]["Bartels (%)"]

crsi_vals, crsi_up, crsi_low, crsi_len = compute_cyclic_rsi(prices, active_dom_p)

# Zeitabstand robust über Median bestimmen (wichtig für Aktien mit Wochenend-Lücken!)
time_diffs = df_analysis.index.to_series().diff().dropna()
time_step = time_diffs.median() if len(time_diffs) > 0 else timedelta(hours=TF_CONFIG[tf_choice]["hours"])
future_times = [df_analysis.index[-1] + time_step * (k + 1) for k in range(forecast_bars)]
all_times = list(df_analysis.index) + future_times

# Replay-Auswertung
n_real_after = len(df_real_after)
n_overlap = min(forecast_bars, n_real_after)
replay_dir_hit = None
replay_corr = None

if n_overlap >= 2:
    real_ov = df_real_after['Close'].values[:n_overlap]
    pred_ov = proj_price[N : N + n_overlap]
    real_vs_start = np.sign(real_ov - prices[-1])
    pred_vs_start = np.sign(pred_ov - prices[-1])
    replay_dir_hit = float(np.mean(real_vs_start == pred_vs_start)) * 100.0
    if np.std(real_ov) > 1e-12 and np.std(pred_ov) > 1e-12:
        replay_corr = float(np.corrcoef(real_ov, pred_ov)[0, 1]) * 100.0
    else:
        replay_corr = 0.0

# ----------------- Tabs -----------------
tab_main, tab_bt, tab_scan, tab_spec = st.tabs([
    "📈 Chart, Zykluswelle & cRSI",
    "📊 Bartels-Backtest (20 Stichtage)",
    "🌐 Multi-Asset Bartels-Scanner",
    "🔬 Goertzel- & Bartels-Spektrum"
])

# ================= TAB 1: HAUPTCHART + ZYKLUSWELLE + cRSI =================
with tab_main:
    if scanner_res["has_genuine_cycle"]:
        st.success(
            f"✅ **Statistisch echter Zyklus erkannt ({selected_asset}, {tf_choice})!** "
            f"Dominante Periode: **{int(active_dom_p)} Kerzen** mit **{active_bartels:.1f} % Bartels-Echtheit**."
        )
    else:
        st.error(
            f"⛔ **Kein signifikanter Zyklus aktiv (Rauschen)!** Bester Kandidat ({int(active_dom_p)} Kerzen) erreicht nur "
            f"**{active_bartels:.1f} % Bartels-Echtheit** (unter Limit {bartels_threshold}%)."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔬 Bartels-Echtheit", f"{active_bartels:.1f} %", "Echt ✅" if scanner_res["has_genuine_cycle"] else "Zufall ⛔")
    c2.metric("🎯 Dominanter Zyklus", f"{int(active_dom_p)} Kerzen", f"Analyse-Fenster: {N} Kerzen")
    c3.metric(
        f"⚡ Dynamischer cRSI ({crsi_len})",
        f"{crsi_vals[-1]:.1f}",
        "Überverkauft (Long)" if crsi_vals[-1] <= crsi_low[-1] else ("Überkauft (Short)" if crsi_vals[-1] >= crsi_up[-1] else "Neutral")
    )
    if replay_dir_hit is not None:
        c4.metric(f"Replay-Treffer ({n_overlap}b)", f"{replay_dir_hit:.1f} %", f"Korrelation: {replay_corr:.1f} %")
    else:
        c4.metric("Stichtag", effective_cutoff_ts.strftime("%d.%m.%Y"), f"Kurs: {prices[-1]:,.4g}")

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        row_heights=[0.52, 0.24, 0.24],
        subplot_titles=(
            f"{selected_asset} ({tf_choice}) – Kurs & Goertzel-Projektion",
            "Isolierte Goertzel-Summenwelle (% Abweichung vom HP-Trend)",
            f"Dynamischer Cyclic RSI (Länge = {crsi_len}, angepasst an {int(active_dom_p)}b-Zyklus)"
        )
    )

    fig.add_trace(go.Scatter(
        x=df_analysis.index, y=df_analysis['Close'], mode='lines',
        name='Bekannter Kurs', line=dict(color='#d1d4dc', width=2)
    ), row=1, col=1)

    if n_real_after > 0:
        fig.add_trace(go.Scatter(
            x=[df_analysis.index[-1]] + list(df_real_after.index),
            y=[float(prices[-1])] + list(df_real_after['Close'].values),
            mode='lines+markers', name='⚪ Realer Kurs NACH Stichtag',
            line=dict(color='#ffffff', width=2.5), marker=dict(size=4)
        ), row=1, col=1)

    proj_color = '#089981' if scanner_res["has_genuine_cycle"] else '#6b7280'
    proj_dash = 'solid' if scanner_res["has_genuine_cycle"] else 'dot'
    fig.add_trace(go.Scatter(
        x=[df_analysis.index[-1]] + future_times,
        y=[float(prices[-1])] + list(proj_price[N:]),
        mode='lines',
        name='🔮 Projektion (Bartels-geprüft)' if scanner_res["has_genuine_cycle"] else '⚠️ Projektion (nur Rauschen)',
        line=dict(color=proj_color, width=3, dash=proj_dash)
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=all_times[:N], y=comp_wave[:N], mode='lines',
        name='Zykluswelle (Historie)', line=dict(color='#3b82f6', width=1.8)
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=all_times[N-1:], y=comp_wave[N-1:], mode='lines',
        name='Zykluswelle (Zukunft)', line=dict(color=proj_color, width=2.5, dash=proj_dash)
    ), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#4b5563", row=2, col=1)

    fig.add_trace(go.Scatter(
        x=df_analysis.index, y=crsi_vals, mode='lines',
        name='cRSI', line=dict(color='#f59e0b', width=2)
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=df_analysis.index, y=crsi_up, mode='lines',
        name='Überkauft (85%)', line=dict(color='#f23645', width=1, dash='dot')
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=df_analysis.index, y=crsi_low, mode='lines',
        name='Überverkauft (15%)', line=dict(color='#089981', width=1, dash='dot')
    ), row=3, col=1)

    for r in [1, 2, 3]:
        fig.add_vline(x=effective_cutoff_ts.timestamp() * 1000, line_width=1.5, line_dash="dash", line_color="#f23645", row=r, col=1)

    fig.update_layout(
        template="plotly_dark", height=760,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

# ================= TAB 2: BARTELS-BACKTEST =================
with tab_bt:
    st.subheader(f"📊 Out-of-Sample Bartels-Backtest ({selected_asset}, {tf_choice})")
    col_b1, col_b2 = st.columns([1, 2])
    with col_b1:
        bt_horizon = st.slider("Prüf-Horizont (Kerzen)", min_value=3, max_value=25, value=8, step=1)
    with col_b2:
        st.write("")
        run_bt = st.button("🧪 20-Stichtage Bartels-Backtest starten", type="primary", use_container_width=True)

    if run_bt:
        with st.spinner("Berechne Goertzel + Bartels über 20 historische Zeitpunkte..."):
            bt_df = run_bartels_backtest(
                df_raw_full, eff_lookback, bt_horizon, min_period, max_period,
                hp_lambda, bartels_threshold, max_composite_cycles, n_tests=20
            )
            st.session_state["bartels_bt_df"] = bt_df

    if "bartels_bt_df" in st.session_state and st.session_state["bartels_bt_df"] is not None:
        bt_df = st.session_state["bartels_bt_df"]
        all_acc = bt_df["_hit"].mean() * 100.0
        gen_df = bt_df[bt_df["_genuine"]]
        gen_acc = gen_df["_hit"].mean() * 100.0 if len(gen_df) > 0 else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Trefferquote (Alle Stichtage)", f"{all_acc:.1f} %", f"{int(bt_df['_hit'].sum())} / {len(bt_df)}")
        m2.metric(f"🔬 Trefferquote (Bartels ≥ {bartels_threshold}%)", f"{gen_acc:.1f} %", f"{len(gen_df)} echte Zyklus-Signale")
        m3.metric("Bartels-Filter Vorteil (Edge)", f"{gen_acc - all_acc:+.1f} %", "Qualitätsgewinn durch Filter")

        st.dataframe(bt_df.drop(columns=["_hit", "_genuine"]), use_container_width=True, hide_index=True)

# ================= TAB 3: MULTI-ASSET BARTELS-SCANNER =================
with tab_scan:
    scan_universe = ALL_STOCKS if is_stock else ALL_COINS
    st.subheader(f"🌐 Multi-Asset Bartels-Scanner ({'Aktien/Indizes' if is_stock else 'Krypto'} – {tf_choice})")
    col_s1, col_s2 = st.columns([1, 2])
    with col_s1:
        num_scan = st.slider("Anzahl Assets", min_value=5, max_value=len(scan_universe), value=min(15, len(scan_universe)), step=5)
    with col_s2:
        st.write("")
        start_scan = st.button("🚀 Assets nach Bartels-Echtheit scannen", type="primary", use_container_width=True)

    if start_scan:
        rows = []
        prog = st.progress(0)
        status_txt = st.empty()
        for i, sym in enumerate(scan_universe[:num_scan]):
            status_txt.text(f"Scanne {sym} ({i+1}/{num_scan})...")
            try:
                dfc = fetch_candles(sym, tf_choice, stock_mode=is_stock)
                if dfc is not None:
                    dfc = dfc[dfc.index <= cutoff_dt]
                    if len(dfc) >= 35:
                        lb_c = min(lookback_bars, len(dfc))
                        p_arr = dfc.iloc[-lb_c:]['Close'].values
                        res_c = run_cycle_scanner(p_arr, min_period, max_period, hp_lambda, bartels_threshold, max_composite_cycles)
                        _, cw, _ = project_genuine_cycles(p_arr, res_c, 10)
                        top_c = res_c["genuine_cycles"][0] if res_c["has_genuine_cycle"] else res_c["top_cycle"]
                        crsi_c, up_c, low_c, _ = compute_cyclic_rsi(p_arr, top_c["Periode"])
                        w_dir = "▲ Long" if cw[len(p_arr) + 4] > cw[len(p_arr) - 1] else "▼ Short"
                        rows.append({
                            "Asset": sym,
                            "Bartels-Echtheit (%)": top_c["Bartels (%)"],
                            "Status": "✅ Echter Zyklus" if res_c["has_genuine_cycle"] else "⛔ Rauschen",
                            "Dom. Periode": f"{int(top_c['Periode'])} Bars",
                            "Zyklus-Richtung (+5b)": w_dir,
                            "cRSI": round(float(crsi_c[-1]), 1),
                            "cRSI Zone": "🟢 Überverkauft" if crsi_c[-1] <= low_c[-1] else ("🔴 Überkauft" if crsi_c[-1] >= up_c[-1] else "⚪ Neutral")
                        })
            except Exception:
                pass
            prog.progress((i + 1) / num_scan)
            time.sleep(0.03)
        prog.empty()
        status_txt.empty()
        if rows:
            st.session_state["bartels_scan"] = pd.DataFrame(rows).sort_values(by="Bartels-Echtheit (%)", ascending=False)

    if "bartels_scan" in st.session_state:
        st.dataframe(
            st.session_state["bartels_scan"],
            column_config={
                "Bartels-Echtheit (%)": st.column_config.ProgressColumn("Bartels-Echtheit", format="%.1f %%", min_value=0, max_value=100)
            },
            use_container_width=True,
            hide_index=True
        )

# ================= TAB 4: GOERTZEL & BARTELS SPEKTRUM =================
with tab_spec:
    st.subheader("🔬 Goertzel-Amplituden & Bartels-Echtheit je Zykluslänge")
    sdf = scanner_res["spec_df"]
    fig_s = make_subplots(specs=[[{"secondary_y": True}]])
    bar_colors = ["#089981" if b >= bartels_threshold else "#374151" for b in sdf["Bartels (%)"]]
    fig_s.add_trace(go.Bar(
        x=sdf["Periode"], y=sdf["Bartels (%)"],
        name="Bartels-Echtheit (%)", marker_color=bar_colors, opacity=0.85
    ), secondary_y=False)
    fig_s.add_trace(go.Scatter(
        x=sdf["Periode"], y=sdf["Amplitude"] * 100.0,
        name="Goertzel-Amplitude (%)", line=dict(color="#f59e0b", width=2)
    ), secondary_y=True)
    fig_s.add_hline(y=bartels_threshold, line_dash="dash", line_color="#f23645", secondary_y=False)
    fig_s.update_layout(template="plotly_dark", height=420, margin=dict(l=20, r=20, t=30, b=20))
    fig_s.update_yaxes(title_text="Bartels-Echtheit (%)", range=[0, 105], secondary_y=False)
    fig_s.update_yaxes(title_text="Zyklus-Amplitude (%)", secondary_y=True)
    st.plotly_chart(fig_s, use_container_width=True)
