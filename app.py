import streamlit as st
import pandas as pd
import numpy as np
import ccxt
import plotly.graph_objects as go
from scipy.signal import find_peaks
from datetime import datetime, timezone, timedelta, date, time as dt_time
import time

# ----------------- Seiten-Konfiguration -----------------
st.set_page_config(
    page_title="Hurst-Ehlers Pro v2 (FFT + Ridge + Regime-Filter)",
    page_icon="⏳",
    layout="wide"
)

st.title("⏳ Hurst-Ehlers Pro v2: FFT-Spektrum, Ridge-Fitting & Regime-Filter")
st.caption(
    "Wissenschaftlich regularisiertes Zyklusmodell mit Log-Space-FFT, L2-Ridge-Regression, "
    "Kaufman-Regime-Filter, Multi-Window-Optimizer und echtem 20-Stichtage-Backtest."
)

@st.cache_resource
def get_exchange():
    return ccxt.kraken({'enableRateLimit': True})

exchange = get_exchange()

TF_CONFIG = {
    "15m": {"fetch_tf": "15m", "resample": None, "limit": 720, "tv": "15",  "hours": 0.25},
    "1h":  {"fetch_tf": "1h",  "resample": None, "limit": 720, "tv": "60",  "hours": 1.0},
    "4h":  {"fetch_tf": "4h",  "resample": None, "limit": 720, "tv": "240", "hours": 4.0},
    "1d":  {"fetch_tf": "1d",  "resample": None, "limit": 720, "tv": "D",   "hours": 24.0},
    "2d":  {"fetch_tf": "1d",  "resample": "2D", "limit": 720, "tv": "2D",  "hours": 48.0},
    "3d":  {"fetch_tf": "1d",  "resample": "3D", "limit": 720, "tv": "3D",  "hours": 72.0},
    "4d":  {"fetch_tf": "1d",  "resample": "4D", "limit": 720, "tv": "4D",  "hours": 96.0},
    "8d":  {"fetch_tf": "1d",  "resample": "8D", "limit": 720, "tv": "8D",  "hours": 192.0},
    "1w":  {"fetch_tf": "1w",  "resample": None, "limit": 500, "tv": "W",   "hours": 168.0}
}

CASCADE_PRESETS = {
    "Wochen-Trichter (1w ➔ 1d ➔ 4h)": ("1w", "1d", "4h"),
    "Mehr-Tages-Trichter (4d ➔ 1d ➔ 4h)": ("4d", "1d", "4h"),
    "Swing-Trichter (2d ➔ 4h ➔ 1h)": ("2d", "4h", "1h"),
    "Intraday-Trichter (1d ➔ 4h ➔ 1h)": ("1d", "4h", "1h"),
    "Daytrading-Trichter (4h ➔ 1h ➔ 15m)": ("4h", "1h", "15m")
}

ALL_COINS = [
    "BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LINK", "NEAR",
    "SUI", "APT", "LTC", "BCH", "UNI", "ATOM", "ARB", "OP", "FIL", "INJ",
    "TIA", "RUNE", "AAVE", "SEI", "RENDER", "ICP", "PEPE"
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
        index=1,
        help="Alle Daten NACH diesem Zeitpunkt werden für das Modell ausgeblendet und dienen als echter Realitäts-Check."
    )

    now_utc = datetime.now(timezone.utc)
    if eval_mode == "🔴 Live (Aktuelle Echtzeit)":
        cutoff_dt = now_utc
        is_replay_mode = False
    elif eval_mode == "⏪ Vor X Tagen / Stunden":
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            days_ago = st.number_input("Tage zurück", min_value=0, max_value=180, value=14, step=1)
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
    st.header("⚙️ 2. Markt & Zeiteinheit")
    selected_coin = st.selectbox("Einzel-Analyse Asset", options=ALL_COINS, index=0)

    tf_options = list(TF_CONFIG.keys())
    tf_choice = st.selectbox("Standard-Timeframe (Hauptchart)", options=tf_options, index=tf_options.index("1d"))
    lookback_bars = st.slider(
        "Historischer Analysebereich (Kerzen)",
        min_value=100, max_value=360, value=180, step=20
    )

    st.markdown("---")
    st.subheader("🛡️ Regime-Filter (Kaufman ER)")
    er_window = st.slider("ER-Fenster (Kerzen)", min_value=10, max_value=40, value=20, step=5)
    er_max_cycle = st.slider(
        "Max. ER für Zyklus-Signal",
        min_value=0.20, max_value=0.60, value=0.38, step=0.02,
        help="Unter diesem Wert liegt ein Seitwärts-/Zyklusmarkt vor. Darüber dominiert ein starker Trend."
    )

    st.markdown("---")
    st.subheader("📐 Hurst FLD Einstellungen")
    show_fld = st.checkbox("⚡ Hurst FLD & Kursziel anzeigen", value=True)
    fld_smooth = st.slider("FLD Glättung (EMA-Periode)", min_value=1, max_value=5, value=2, step=1)

    st.markdown("---")
    st.subheader("🔭 Top-Down Trichter Kaskade")
    cascade_choice = st.selectbox(
        "Kaskaden-Stufen (Makro ➔ Meso ➔ Mikro)",
        options=list(CASCADE_PRESETS.keys()),
        index=0
    )

    st.markdown("---")
    st.subheader("🤖 Multi-Window Auto-Optimizer")
    auto_optimize = st.checkbox(
        "⚡ Multi-Window Optimizer aktivieren",
        value=True,
        help="Kalibriert Zyklen, WLS-Gewichtung und Ridge-Dämpfung über 5 rollierende historische Fenster VOR dem Stichtag."
    )
    opt_horizon = st.slider(
        "Optimierungs-Horizont (Kerzen)",
        min_value=5, max_value=20, value=10, step=1,
        help="Auf wie viele Kerzen nach vorne die Richtungs- und Kurventrefferquote kalibriert wird."
    )

    recency_focus_manual = st.slider(
        "Gegenwarts-Fokus (WLS)",
        min_value=0.0, max_value=2.0, value=1.0, step=0.25,
        disabled=auto_optimize
    )
    ridge_lambda_manual = st.slider(
        "Ridge-Regularisierung (L2)",
        min_value=0.1, max_value=10.0, value=2.0, step=0.5,
        disabled=auto_optimize,
        help="Dämpft übertriebene Wellen-Amplituden und verhindert Overfitting."
    )
    num_components_manual = st.slider(
        "Anzahl kombinierter Zyklen",
        min_value=1, max_value=4, value=2, step=1,
        disabled=auto_optimize
    )
    anchor_to_last = st.checkbox(
        "Konstante Verankerung am Stichtags-Kurs",
        value=True,
        help="Verschiebt die Projektion konstant auf den letzten Schlusskurs (ohne künstlichen Decay-Gegentrend)."
    )

    st.markdown("---")
    st.subheader("📡 FFT-Spektrum & Horizont")
    min_period = st.number_input("Min. Zykluslänge (Kerzen)", min_value=6, max_value=30, value=8, step=1)
    max_period = st.number_input("Max. Zykluslänge (Kerzen)", min_value=25, max_value=150, value=80, step=5)
    forecast_bars = st.slider("Zukunfts-Projektion ab Stichtag (Kerzen)", min_value=10, max_value=80, value=25, step=5)

    st.button("🔄 Analyse aktualisieren", use_container_width=True)

# ----------------- Daten abrufen -----------------
@st.cache_data(ttl=180)
def fetch_candles(coin, tf_key):
    cfg = TF_CONFIG[tf_key]
    symbol = f"{coin}/USD"
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=cfg["fetch_tf"], limit=cfg["limit"])
    if not ohlcv or len(ohlcv) < 60:
        return None

    cols = ['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']
    df = pd.DataFrame(ohlcv, columns=cols)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df.set_index('timestamp', inplace=True)

    if cfg["resample"]:
        df = df.resample(cfg["resample"]).agg({
            'Open': 'first',
            'High': 'max',
            'Low': 'min',
            'Close': 'last',
            'Volume': 'sum'
        }).dropna()

    return df

# ----------------- 0. Regime-Filter: Kaufman Efficiency Ratio -----------------
def compute_kaufman_er(prices, window=20):
    if len(prices) < window + 1:
        return 0.5, "⚠️ Zu wenig Daten"
    recent = prices[-(window + 1):]
    net_change = abs(recent[-1] - recent[0])
    volatility = float(np.sum(np.abs(np.diff(recent))))
    er = float(net_change / volatility) if volatility > 1e-12 else 0.0

    if er < 0.30:
        label = "🟢 Zyklus-Markt (Ideal)"
    elif er <= 0.45:
        label = "🟡 Übergangsphase (Vorsicht)"
    else:
        label = "🔴 Starker Trend (Zyklus meiden)"
    return round(er, 3), label

# ----------------- 1. Verbesserte FFT-Spektralanalyse (Log-Detrended) -----------------
def detect_cycles_fft(prices, min_p, max_p, max_comp=6):
    log_p = np.log(np.maximum(prices, 1e-12))
    n = len(log_p)
    x = np.arange(n, dtype=float)

    # Linearer Trend im Log-Raum entfernen (kein np.diff!)
    slope, intercept = np.polyfit(x, log_p, 1)
    detrended = log_p - (slope * x + intercept)

    # Hanning-Fenster reduziert Spectral Leakage
    windowed = detrended * np.hanning(n)

    # Zero-Padding für feinere Frequenzauflösung
    n_fft = max(512, int(2 ** np.ceil(np.log2(n * 4))))
    fft_mag = np.abs(np.fft.rfft(windowed, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft)

    eff_max_p = min(float(max_p), max(float(min_p) + 4.0, n / 2.2))
    valid_mask = (freqs > 0) & ((1.0 / freqs) >= min_p) & ((1.0 / freqs) <= eff_max_p)

    if not np.any(valid_mask):
        return int(min_p), 0.0, [float(min_p)] * max_comp, np.array([min_p]), np.array([0.0])

    valid_periods = 1.0 / freqs[valid_mask]
    valid_power = fft_mag[valid_mask]

    # Sortiere aufsteigend nach Periode für sauberen Plot & Peak-Suche
    order = np.argsort(valid_periods)
    valid_periods = valid_periods[order]
    valid_power = valid_power[order]

    max_pow = float(np.max(valid_power)) if len(valid_power) > 0 else 1.0
    norm_power = valid_power / max_pow if max_pow > 1e-12 else np.zeros_like(valid_power)

    # Diskrete Perioden-Bins für sauberes Balkendiagramm
    int_periods = np.arange(int(min_p), int(eff_max_p) + 1)
    binned_scores = np.zeros(len(int_periods))
    for i, ip in enumerate(int_periods):
        mask_bin = (valid_periods >= ip - 0.5) & (valid_periods < ip + 0.5)
        if np.any(mask_bin):
            binned_scores[i] = float(np.max(norm_power[mask_bin]))

    peaks, _ = find_peaks(binned_scores, distance=4, prominence=0.08)

    candidate_p = []
    if len(peaks) > 0:
        sorted_peaks = peaks[np.argsort(binned_scores[peaks])[::-1]]
        for idx in sorted_peaks:
            p_val = float(int_periods[idx])
            # Vermeide zu eng beieinander liegende Frequenzen (Kollinearität)
            if all(abs(p_val - existing) / existing > 0.18 for existing in candidate_p):
                candidate_p.append(p_val)
            if len(candidate_p) >= max_comp:
                break

    if not candidate_p:
        best_idx = int(np.argmax(binned_scores))
        candidate_p = [float(int_periods[best_idx])]

    dom_period = int(round(candidate_p[0]))
    # Spektrale Klarheit: Anteil der Energie im dominanten Peak gegenüber dem Durchschnitt
    mean_pow = float(np.mean(binned_scores)) + 1e-8
    snr = min(100.0, (float(np.max(binned_scores)) / mean_pow) * 20.0)

    while len(candidate_p) < max_comp:
        harm = max(float(min_p), round(candidate_p[0] / (len(candidate_p) + 1), 1))
        if all(abs(harm - existing) > 1.5 for existing in candidate_p):
            candidate_p.append(harm)
        else:
            candidate_p.append(max(float(min_p), round(candidate_p[-1] * 0.72, 1)))

    return dom_period, round(snr, 1), candidate_p, int_periods, binned_scores

# ----------------- 2. Hurst FLD Berechnung -----------------
def compute_hurst_fld(df_slice, dom_period, smooth_len=2):
    closes = df_slice['Close'].values
    highs = df_slice['High'].values
    lows = df_slice['Low'].values
    n = len(closes)

    if smooth_len > 1:
        src = pd.Series(closes).ewm(span=smooth_len, adjust=False).mean().values
    else:
        src = closes.copy()

    lag = max(2, int(round(dom_period / 2.0)))

    fld_hist = np.full(n, np.nan)
    if n > lag:
        fld_hist[lag:] = src[:-lag]

    fld_future = src[-lag:]
    time_step = df_slice.index[-1] - df_slice.index[-2]
    fld_future_times = [df_slice.index[-1] + time_step * (k + 1) for k in range(lag)]

    current_fld_level = float(fld_hist[-1]) if not np.isnan(fld_hist[-1]) else float(closes[-1])
    last_close = float(closes[-1])

    above_fld = last_close > current_fld_level
    last_cross_idx = None
    last_cross_type = None
    target_price = None
    cross_price = None

    for i in range(lag + 1, n):
        if np.isnan(fld_hist[i - 1]) or np.isnan(fld_hist[i]):
            continue
        if closes[i - 1] <= fld_hist[i - 1] and closes[i] > fld_hist[i]:
            last_cross_idx = i
            last_cross_type = "BULL"
            cross_price = float(fld_hist[i])
            win_start = max(0, i - dom_period)
            recent_low = float(np.min(lows[win_start : i + 1]))
            target_price = cross_price + (cross_price - recent_low)
        elif closes[i - 1] >= fld_hist[i - 1] and closes[i] < fld_hist[i]:
            last_cross_idx = i
            last_cross_type = "BEAR"
            cross_price = float(fld_hist[i])
            win_start = max(0, i - dom_period)
            recent_high = float(np.max(highs[win_start : i + 1]))
            target_price = cross_price - (recent_high - cross_price)

    dist_pct = ((last_close - current_fld_level) / current_fld_level) * 100.0
    if above_fld:
        status_str = f"🟢 Kurs über FLD (+{dist_pct:.2f}%) | Short-Trigger < {current_fld_level:,.4g}"
    else:
        status_str = f"🔴 Kurs unter FLD ({dist_pct:.2f}%) | Long-Trigger > {current_fld_level:,.4g}"

    return {
        "lag": lag,
        "fld_hist": fld_hist,
        "fld_future": fld_future,
        "fld_future_times": fld_future_times,
        "current_fld": current_fld_level,
        "above_fld": above_fld,
        "status_str": status_str,
        "last_cross_idx": last_cross_idx,
        "last_cross_type": last_cross_type,
        "cross_price": cross_price,
        "target_price": target_price
    }

# ----------------- 3. Log-Space Ridge-Regularisiertes WLS-Fitting -----------------
def fit_ridge_cycle_model(prices, cycle_periods, forecast_n, weight_strength, ridge_lambda, anchor_last):
    log_prices = np.log(np.maximum(prices, 1e-12))
    N = len(log_prices)
    x = np.arange(N, dtype=float)
    total_len = N + forecast_n
    x_full = np.arange(total_len, dtype=float)

    # Moderate Gewichtung (verhindert, dass ältere Kerzen komplett ignoriert werden)
    if weight_strength > 0:
        weights = np.exp(np.linspace(-weight_strength, 0.0, N))
    else:
        weights = np.ones(N)
    weights = weights / np.mean(weights)

    # Immer stabiler linearer Trend im Log-Raum (kein explodierendes Polynom)
    slope, intercept = np.polyfit(x, log_prices, deg=1, w=np.sqrt(weights))
    trend_hist = slope * x + intercept

    # Gedämpfte Trend-Extrapolation in die Zukunft (50% Dämpfung gegen Überschießen)
    last_trend = trend_hist[-1]
    trend_future = last_trend + slope * 0.5 * np.arange(1, forecast_n + 1)
    trend_full = np.concatenate([trend_hist, trend_future])

    detrended = log_prices - trend_hist

    # Design-Matrix für Cosinus & Sinus
    basis_cols = []
    for p in cycle_periods:
        w = 2.0 * np.pi / p
        basis_cols.append(np.cos(w * x))
        basis_cols.append(np.sin(w * x))
    A_mat = np.column_stack(basis_cols)

    # Gewichtete Ridge-Regression (L2-Regularisierung)
    W_sqrt = np.sqrt(weights)[:, None]
    A_w = A_mat * W_sqrt
    y_w = detrended * np.sqrt(weights)

    AtA = A_w.T @ A_w
    reg_eye = ridge_lambda * np.eye(AtA.shape[0])
    coefs = np.linalg.solve(AtA + reg_eye, A_w.T @ y_w)

    composite_wave_log = np.zeros(total_len)
    wave_dict = {}
    wave_specs = []

    for idx, p in enumerate(cycle_periods):
        c_cos = float(coefs[2 * idx])
        c_sin = float(coefs[2 * idx + 1])
        amp = float(np.sqrt(c_cos**2 + c_sin**2))
        phase = float(np.arctan2(c_sin, c_cos))

        w = 2.0 * np.pi / p
        wave_full = amp * np.cos(w * x_full - phase)

        label = f"⭐ Hauptzyklus ({p:.1f} Bars)" if idx == 0 else f"Zyklus #{idx+1} ({p:.1f} Bars)"
        wave_dict[label] = wave_full * 100.0  # In % Abweichung für lesbaren Plot
        composite_wave_log += wave_full

        wave_specs.append({
            "period": float(p),
            "amp": amp,
            "phase": phase,
            "w": float(w),
            "label": f"{int(round(p))}b"
        })

    projected_log = trend_full + composite_wave_log

    # Konstantes Anchoring im Log-Raum: verschiebt die Höhe, aber verfälscht NIEMALS die Richtung!
    if anchor_last:
        gap_log = log_prices[-1] - projected_log[N - 1]
        projected_log[N:] += gap_log

    projected_price = np.exp(projected_log)

    recent_len = min(50, N)
    if np.std(prices[-recent_len:]) > 1e-12 and np.std(projected_price[N - recent_len : N]) > 1e-12:
        fit_r = float(np.corrcoef(prices[-recent_len:], projected_price[N - recent_len : N])[0, 1]) * 100.0
    else:
        fit_r = 0.0

    return projected_price, wave_dict, max(0.0, fit_r), wave_specs, composite_wave_log

# ----------------- 4. Treiber- & Synchronisations-Analyse -----------------
def analyze_turning_point_drivers(bar_idx_full, is_peak, wave_specs):
    sync_waves = []
    opposing_waves = []
    best_trigger_label = "—"
    max_curvature = -1.0

    aligned_energy = 0.0
    total_energy = 0.0

    for spec in wave_specs:
        p = spec["period"]
        amp = spec["amp"]
        w = spec["w"]
        phase = spec["phase"]

        angle = w * bar_idx_full - phase
        cos_val = float(np.cos(angle))
        alignment = cos_val if is_peak else -cos_val
        curvature_force = amp * (w ** 2)

        total_energy += amp
        if alignment > 0:
            aligned_energy += amp * alignment
            if alignment * curvature_force > max_curvature:
                max_curvature = alignment * curvature_force
                best_trigger_label = f"Zyklus {int(round(p))} Bars ({int(round(alignment * 100))}% Phase)"

        if alignment >= 0.5:
            pct_align = int(round(alignment * 100))
            sync_waves.append((alignment * amp, f"{int(round(p))} Bars ({pct_align}%)"))
        elif alignment <= -0.4:
            opposing_waves.append(f"{int(round(p))}b")

    sync_waves.sort(key=lambda x: x[0], reverse=True)
    sync_str = ", ".join([item[1] for item in sync_waves]) if sync_waves else "Nur schwache Teilwellen"
    opp_str = ", ".join(opposing_waves) if opposing_waves else "Keine (Freie Bahn)"

    sync_score = round((aligned_energy / total_energy) * 100.0, 1) if total_energy > 0 else 0.0
    sync_count_str = f"{len(sync_waves)} / {len(wave_specs)} Wellen"

    return {
        "sync_count": sync_count_str,
        "sync_score": sync_score,
        "trigger": best_trigger_label,
        "drivers": sync_str,
        "opposing": opp_str
    }

# ----------------- 5. Multi-Window Walk-Forward Auto-Optimizer -----------------
def run_multi_window_optimizer(full_prices_before_cutoff, lookback_n, horizon_n, min_p, max_p, anchor_last, n_windows=5):
    """
    Testet ein kompaktes, regularisiertes Raster über mehrere historische Fenster,
    um Data-Snooping auf ein einzelnes Fenster zu vermeiden.
    Bewertet wird die Horizont-Richtung (Kurs in +k Bars vs. Stichtag) + Kurvenkorrelation.
    """
    cycle_counts = [2, 3, 4]
    wls_focus_list = [0.5, 1.0, 1.5]
    ridge_list = [1.0, 3.0, 6.0]

    total_avail = len(full_prices_before_cutoff)
    step = max(3, horizon_n // 2)
    window_ends = []
    for k in range(n_windows):
        end_idx = total_avail - horizon_n - k * step
        if end_idx >= lookback_n:
            window_ends.append(end_idx)

    if not window_ends:
        fallback = pd.Series({
            "Zyklen": 2, "WLS-Fokus": 1.0, "Ridge-L2": 2.0,
            "Horizont-Treffer (%)": 50.0, "Korrelation (%)": 0.0, "Gesamt-Score": 25.0
        })
        return fallback, pd.DataFrame([fallback])

    # Vorberechnung der FFT-Peaks pro Fenster (spart Rechenzeit)
    window_data = []
    for end_idx in window_ends:
        train_p = full_prices_before_cutoff[end_idx - lookback_n : end_idx]
        actual_p = full_prices_before_cutoff[end_idx : end_idx + horizon_n]
        _, _, peaks_w, _, _ = detect_cycles_fft(train_p, min_p, max_p, max_comp=5)
        window_data.append((train_p, actual_p, peaks_w))

    eval_checkpoints = sorted(list(set([max(1, horizon_n // 3), max(2, (2 * horizon_n) // 3), horizon_n - 1])))
    results = []

    for n_comp in cycle_counts:
        for w_foc in wls_focus_list:
            for r_lam in ridge_list:
                horizon_hits = []
                corrs = []

                for train_p, actual_p, peaks_w in window_data:
                    sub_p = peaks_w[:n_comp]
                    proj_full, _, _, _, _ = fit_ridge_cycle_model(
                        train_p, sub_p, horizon_n, w_foc, r_lam, anchor_last
                    )
                    fc_curve = proj_full[len(train_p):]
                    start_p = train_p[-1]

                    # Horizont-Trefferquote: Stimmt die Gesamtrichtung vom Stichtag zu den Checkpoints?
                    for cp in eval_checkpoints:
                        if cp < len(actual_p):
                            real_dir = np.sign(actual_p[cp] - start_p)
                            pred_dir = np.sign(fc_curve[cp] - start_p)
                            horizon_hits.append(1.0 if real_dir == pred_dir else 0.0)

                    if np.std(actual_p) > 1e-12 and np.std(fc_curve) > 1e-12:
                        corrs.append(float(np.corrcoef(actual_p, fc_curve)[0, 1]) * 100.0)
                    else:
                        corrs.append(0.0)

                avg_dir = float(np.mean(horizon_hits)) * 100.0 if horizon_hits else 50.0
                avg_corr = float(np.mean(corrs)) if corrs else 0.0
                combined = 0.65 * avg_dir + 0.35 * max(0.0, avg_corr)

                results.append({
                    "Zyklen": n_comp,
                    "WLS-Fokus": w_foc,
                    "Ridge-L2": r_lam,
                    "Horizont-Treffer (%)": round(avg_dir, 1),
                    "Korrelation (%)": round(avg_corr, 1),
                    "Gesamt-Score": round(combined, 1)
                })

    res_df = pd.DataFrame(results).sort_values(by="Gesamt-Score", ascending=False).reset_index(drop=True)
    return res_df.iloc[0], res_df

# ----------------- 6. Statistischer 20-Stichtage-Backtest -----------------
def run_rolling_oos_backtest(df_full, lookback_n, eval_horizon, min_p, max_p, n_comp, w_foc, r_lam, anchor_last, er_win, er_thresh, n_tests=20):
    prices_all = df_full['Close'].values
    times_all = df_full.index
    total_len = len(prices_all)

    max_end = total_len - eval_horizon
    min_start = lookback_n
    if max_end <= min_start + 5:
        return None

    indices = np.linspace(min_start, max_end - 1, min(n_tests, max_end - min_start), dtype=int)
    indices = np.unique(indices)

    rows = []
    for idx in indices:
        train_p = prices_all[idx - lookback_n : idx]
        actual_p = prices_all[idx : idx + eval_horizon]
        start_p = train_p[-1]
        cutoff_ts = times_all[idx - 1]

        er_val, er_lbl = compute_kaufman_er(train_p, window=er_win)
        is_cycle_regime = er_val <= er_thresh

        _, _, peaks_bt, _, _ = detect_cycles_fft(train_p, min_p, max_p, max_comp=5)
        proj_full, _, _, _, _ = fit_ridge_cycle_model(
            train_p, peaks_bt[:n_comp], eval_horizon, w_foc, r_lam, anchor_last
        )
        fc_curve = proj_full[len(train_p):]

        real_ret = ((actual_p[-1] - start_p) / start_p) * 100.0
        pred_ret = ((fc_curve[-1] - start_p) / start_p) * 100.0
        hit = (np.sign(real_ret) == np.sign(pred_ret))

        corr = 0.0
        if np.std(actual_p) > 1e-12 and np.std(fc_curve) > 1e-12:
            corr = float(np.corrcoef(actual_p, fc_curve)[0, 1]) * 100.0

        rows.append({
            "Stichtag": cutoff_ts.strftime("%d.%m.%Y %H:%M"),
            "Kaufman ER": er_val,
            "Regime": "✅ Zyklus" if is_cycle_regime else "⛔ Trend",
            "Prognose (%)": round(pred_ret, 2),
            "Realität (%)": round(real_ret, 2),
            "Treffer": "✅ Ja" if hit else "❌ Nein",
            "Korrelation (%)": round(corr, 1),
            "_hit_num": 1 if hit else 0,
            "_cycle_ok": is_cycle_regime
        })

    return pd.DataFrame(rows)

# ----------------- 7. Top-Down Trichter mit Prüfzeitpunkt-Cutoff -----------------
def compute_tf_continuous_projection(coin, tf_key, cutoff_time, min_p, max_p, n_comp, w_foc, r_lam, smooth_fld=2):
    df_full = fetch_candles(coin, tf_key)
    if df_full is None:
        return None

    df_tf = df_full[df_full.index <= cutoff_time].copy()
    df_after = df_full[df_full.index > cutoff_time].copy()

    if len(df_tf) < 60:
        return None

    sub_df = df_tf.iloc[-min(len(df_tf), 200):].copy()
    prices_tf = sub_df['Close'].values
    n_tf = len(prices_tf)

    dom_p, dom_c, peaks_tf, _, _ = detect_cycles_fft(prices_tf, min_p, max_p, max_comp=6)
    sel_p = peaks_tf[:n_comp]

    _, _, _, specs_tf, comp_wave_tf = fit_ridge_cycle_model(
        prices_tf, sel_p, 10, w_foc, r_lam, True
    )

    fld_info = compute_hurst_fld(sub_df, dom_p, smooth_len=smooth_fld)

    t_last = sub_df.index[-1]
    dt_bar = sub_df.index[-1] - sub_df.index[-2]

    return {
        "df": sub_df,
        "df_after": df_after,
        "N": n_tf,
        "t_last": t_last,
        "dt_bar": dt_bar,
        "dom_p": dom_p,
        "dom_conf": dom_c,
        "specs": specs_tf,
        "fld_info": fld_info
    }

def evaluate_wave_normalized_at_timestamps(tf_model, target_timestamps):
    N = tf_model["N"]
    t_last = tf_model["t_last"]
    dt_sec = tf_model["dt_bar"].total_seconds()
    specs = tf_model["specs"]

    bar_offsets = np.array([(ts - t_last).total_seconds() / dt_sec for ts in target_timestamps])
    x_cont = (N - 1) + bar_offsets

    wave_vals = np.zeros(len(target_timestamps))
    total_amp = 0.0

    for sp in specs:
        w = sp["w"]
        amp = sp["amp"]
        phase = sp["phase"]
        wave_vals += amp * np.cos(w * x_cont - phase)
        total_amp += amp

    if total_amp > 1e-12:
        norm_wave = (wave_vals / total_amp) * 100.0
    else:
        norm_wave = wave_vals

    return norm_wave

# ----------------- Einzel-Asset Hauptausführung mit Cutoff -----------------
with st.spinner(f"Berechne FFT-Ridge-Modell zum Prüfzeitpunkt {cutoff_dt.strftime('%d.%m.%Y %H:%M')} für {selected_coin}..."):
    df_raw_full = fetch_candles(selected_coin, tf_choice)

if df_raw_full is None or len(df_raw_full) < 90:
    st.error("Nicht genügend Kurshistorie verfügbar.")
    st.stop()

df_up_to_cutoff = df_raw_full[df_raw_full.index <= cutoff_dt].copy()
df_real_after_cutoff = df_raw_full[df_raw_full.index > cutoff_dt].copy()

min_required = lookback_bars + opt_horizon + 15
if len(df_up_to_cutoff) < min_required:
    st.warning("Für diesen frühen Prüfzeitpunkt wird der Lookback automatisch an die verfügbare Historie angepasst.")
    lookback_bars = max(70, len(df_up_to_cutoff) - opt_horizon - 15)
    if lookback_bars < 60:
        st.error("Bitte wähle einen etwas späteren Prüfzeitpunkt (nicht genügend historische Kerzen vor dem Datum).")
        st.stop()

# Multi-Window Auto-Optimizer (arbeitet strikt VOR dem Prüfzeitpunkt)
opt_df = None
if auto_optimize:
    best_cfg, opt_df = run_multi_window_optimizer(
        df_up_to_cutoff['Close'].values,
        lookback_bars,
        opt_horizon,
        min_period,
        max_period,
        anchor_to_last,
        n_windows=5
    )
    active_num_comp = int(best_cfg["Zyklen"])
    active_wls_focus = float(best_cfg["WLS-Fokus"])
    active_ridge_lambda = float(best_cfg["Ridge-L2"])
else:
    active_num_comp = int(num_components_manual)
    active_wls_focus = float(recency_focus_manual)
    active_ridge_lambda = float(ridge_lambda_manual)

# Modell-Berechnung exakt am Prüfzeitpunkt
df_analysis = df_up_to_cutoff.iloc[-lookback_bars:].copy()
prices = df_analysis['Close'].values
N = len(prices)
effective_cutoff_ts = df_analysis.index[-1]

er_value, er_status = compute_kaufman_er(prices, window=er_window)
regime_is_cycle = er_value <= er_max_cycle

dom_period, dom_conf, all_live_peaks, spec_periods, spec_scores = detect_cycles_fft(
    prices, min_period, max_period, max_comp=6
)
active_periods = all_live_peaks[:active_num_comp]

projected_price, wave_dict, recent_fit_quality, live_wave_specs, _ = fit_ridge_cycle_model(
    prices, active_periods, forecast_bars, active_wls_focus, active_ridge_lambda, anchor_to_last
)

fld_data = compute_hurst_fld(df_analysis, dom_period, smooth_len=fld_smooth)

time_step = df_analysis.index[-1] - df_analysis.index[-2]
future_times = [df_analysis.index[-1] + time_step * (k + 1) for k in range(forecast_bars)]
all_times = list(df_analysis.index) + future_times

future_curve = projected_price[N:]
peaks, _ = find_peaks(future_curve, distance=2)
troughs, _ = find_peaks(-future_curve, distance=2)

# ----------------- Auswertung gegen den ECHTEN Kurs nach dem Prüfzeitpunkt -----------------
n_real_after = len(df_real_after_cutoff)
n_overlap = min(forecast_bars, n_real_after)

replay_horizon_acc = None
replay_bar_acc = None
replay_corr = None
real_after_peaks = np.array([])
real_after_troughs = np.array([])

if n_overlap >= 2:
    start_price = float(prices[-1])
    real_overlap_prices = df_real_after_cutoff['Close'].values[:n_overlap]
    pred_overlap_prices = future_curve[:n_overlap]

    if np.std(real_overlap_prices) > 1e-12 and np.std(pred_overlap_prices) > 1e-12:
        replay_corr = float(np.corrcoef(real_overlap_prices, pred_overlap_prices)[0, 1]) * 100.0
    else:
        replay_corr = 0.0

    # 1. Horizont-Richtung (Kurs zum Zeitpunkt t vs. Stichtag -> deutlich weniger Rauschen!)
    real_vs_start = np.sign(real_overlap_prices - start_price)
    pred_vs_start = np.sign(pred_overlap_prices - start_price)
    replay_horizon_acc = float(np.mean(real_vs_start == pred_vs_start)) * 100.0

    # 2. Bar-zu-Bar Richtung (zum Vergleich)
    r_diff = np.sign(np.diff(real_overlap_prices))
    p_diff = np.sign(np.diff(pred_overlap_prices))
    replay_bar_acc = float(np.mean(r_diff == p_diff)) * 100.0

    real_after_peaks, _ = find_peaks(df_real_after_cutoff['High'].values, distance=2)
    real_after_troughs, _ = find_peaks(-df_real_after_cutoff['Low'].values, distance=2)

turning_points = []
for p in peaks:
    drv = analyze_turning_point_drivers(N + p, is_peak=True, wave_specs=live_wave_specs)
    fld_at_tp = f"< {fld_data['fld_future'][p]:,.4g}" if p < len(fld_data['fld_future']) else f"< {fld_data['current_fld']:,.4g} (dyn.)"
    if p < n_real_after:
        if len(real_after_peaks) > 0:
            min_d = int(np.min(np.abs(real_after_peaks - p)))
            real_check = "✅ Exakter Volltreffer (0 Bars)" if min_d == 0 else (f"✅ Treffer in Toleranz (±{min_d} Bar)" if min_d <= 2 else f"❌ Abweichung ({min_d} Bars)")
        else:
            real_check = "❌ Kein lokales Hoch im Zeitraum"
    else:
        real_check = "⏳ Liegt noch in der Zukunft"

    turning_points.append({
        "Typ": "▼ Zyklus-HOCH (Top)",
        "Prognose-Zeitpunkt": future_times[p].strftime("%d.%m.%Y %H:%M"),
        "Ab Stichtag": f"+{p + 1} Bars",
        "Realitäts-Check (Ist)": real_check,
        "FLD Bestätigungs-Trigger": f"Short {fld_at_tp}",
        "Cluster-Stärke (%)": drv["sync_score"],
        "Haupt-Trigger": drv["trigger"],
        "Synchrone Treiber": drv["drivers"],
        "Kerzen entfernt": int(p + 1)
    })

for t in troughs:
    drv = analyze_turning_point_drivers(N + t, is_peak=False, wave_specs=live_wave_specs)
    fld_at_tp = f"> {fld_data['fld_future'][t]:,.4g}" if t < len(fld_data['fld_future']) else f"> {fld_data['current_fld']:,.4g} (dyn.)"
    if t < n_real_after:
        if len(real_after_troughs) > 0:
            min_d = int(np.min(np.abs(real_after_troughs - t)))
            real_check = "✅ Exakter Volltreffer (0 Bars)" if min_d == 0 else (f"✅ Treffer in Toleranz (±{min_d} Bar)" if min_d <= 2 else f"❌ Abweichung ({min_d} Bars)")
        else:
            real_check = "❌ Kein lokales Tief im Zeitraum"
    else:
        real_check = "⏳ Liegt noch in der Zukunft"

    turning_points.append({
        "Typ": "▲ Zyklus-TIEF (Boden)",
        "Prognose-Zeitpunkt": future_times[t].strftime("%d.%m.%Y %H:%M"),
        "Ab Stichtag": f"+{t + 1} Bars",
        "Realitäts-Check (Ist)": real_check,
        "FLD Bestätigungs-Trigger": f"Long {fld_at_tp}",
        "Cluster-Stärke (%)": drv["sync_score"],
        "Haupt-Trigger": drv["trigger"],
        "Synchrone Treiber": drv["drivers"],
        "Kerzen entfernt": int(t + 1)
    })

# ----------------- Detail-Tabs -----------------
tab_main, tab_bt, tab_funnel, tab1, tab_scan, tab_opt, tab2 = st.tabs([
    "📈 Hauptchart + Prüfzeitpunkt",
    "📊 Statistischer Backtest (20 Stichtage)",
    "🔭 Top-Down Trichter",
    "🎯 Wendepunkte & Ist-Check",
    "🌐 Multi-Coin Scanner",
    "🏆 Multi-Window Optimizer",
    "🌊 Einzelwellen & FFT-Spektrum"
])

# ================= TAB 1: HAUPTCHART + REPLAY CHECK =================
with tab_main:
    if not regime_is_cycle:
        st.warning(
            f"⚠️ **Regime-Warnung am Stichtag:** Kaufman Efficiency Ratio = **{er_value:.2f}** (über Limit {er_max_cycle:.2f}). "
            f"Der Markt befindet sich in einer starken Trendphase – reine Sinus-Zyklusprognosen sind hier statistisch unzuverlässig. "
            f"Nutze primär den FLD-Trend-Trigger."
        )

    if is_replay_mode and n_overlap >= 2:
        st.info(
            f"⏳ **Zeitreise-Prüfmodus ({effective_cutoff_ts.strftime('%d.%m.%Y %H:%M UTC')}):** "
            f"Über **{n_overlap} echte Kerzen** danach erzielte das Modell eine **Horizont-Trefferquote von {replay_horizon_acc:.1f}%** "
            f"(Kurven-Korrelation: **{replay_corr:.1f}%** | Bar-zu-Bar: {replay_bar_acc:.1f}%)."
        )
    elif is_replay_mode:
        st.info(f"⏳ **Zeitreise-Prüfmodus:** Stichtag `{effective_cutoff_ts.strftime('%d.%m.%Y %H:%M UTC')}` ({n_real_after} Kerzen seitdem vergangen).")
    else:
        st.success(f"🔴 **Live-Echtzeit-Modus:** Prognose ab der aktuellen Kerze ({effective_cutoff_ts.strftime('%d.%m.%Y %H:%M UTC')}).")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🛡️ Regime (Kaufman ER)", f"{er_value:.2f}", er_status)
    c2.metric("🎯 Dom. FFT-Zyklus", f"{dom_period} Kerzen", f"SNR-Klarheit: {dom_conf:.0f}%")
    c3.metric("⚡ FLD-Trigger", f"{fld_data['current_fld']:,.4g} $", "Darüber (Bull)" if fld_data["above_fld"] else "Darunter (Bear)")
    c4.metric("⚙️ Aktive Parameter", f"{active_num_comp} Zyklen", f"WLS {active_wls_focus} | Ridge {active_ridge_lambda}")

    if replay_horizon_acc is not None:
        c5.metric(f"✅ Horizont-Treffer ({n_overlap}b)", f"{replay_horizon_acc:.1f} %", f"Korrelation: {replay_corr:.1f} %")
    else:
        c5.metric("In-Sample Fit", f"{recent_fit_quality:.1f} %", f"Stichtag: {effective_cutoff_ts.strftime('%d.%m.')}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_analysis.index, y=df_analysis['Close'], mode='lines',
        name='Bekannter Kurs (bis Stichtag)', line=dict(color='#d1d4dc', width=2)
    ))

    if n_real_after > 0:
        real_after_x = [df_analysis.index[-1]] + list(df_real_after_cutoff.index)
        real_after_y = [float(df_analysis['Close'].iloc[-1])] + list(df_real_after_cutoff['Close'].values)
        fig.add_trace(go.Scatter(
            x=real_after_x, y=real_after_y, mode='lines+markers',
            name='⚪ Echter Kurs NACH Stichtag (Realität)',
            line=dict(color='#ffffff', width=2.8),
            marker=dict(size=5, color='#ffffff')
        ))

    if show_fld:
        fig.add_trace(go.Scatter(
            x=df_analysis.index, y=fld_data["fld_hist"], mode='lines',
            name='⚡ Hurst FLD (bis Stichtag)', line=dict(color='#ec4899', width=1.6)
        ))
        fld_fut_x = [df_analysis.index[-1]] + fld_data["fld_future_times"]
        fld_fut_y = [fld_data["current_fld"]] + list(fld_data["fld_future"])
        fig.add_trace(go.Scatter(
            x=fld_fut_x, y=fld_fut_y, mode='lines',
            name=f'🔮 Zukünftige FLD (+{fld_data["lag"]}b)',
            line=dict(color='#ec4899', width=2.2, dash='dash')
        ))
        if fld_data["target_price"] is not None:
            is_bull_c = fld_data["last_cross_type"] == "BULL"
            fig.add_hline(
                y=fld_data["target_price"], line_width=1.3, line_dash="dot",
                line_color="#089981" if is_bull_c else "#f23645",
                annotation_text=f"🎯 Hurst 1:1 FLD-Ziel: {fld_data['target_price']:,.4g}",
                annotation_position="top left"
            )

    fig.add_trace(go.Scatter(
        x=df_analysis.index, y=projected_price[:N], mode='lines',
        name='FFT-Ridge Fit (In-Sample)', line=dict(color='#3b82f6', width=1.5, dash='dot')
    ))

    proj_x = [df_analysis.index[-1]] + future_times
    proj_y = [float(prices[-1]) if anchor_to_last else projected_price[N - 1]] + list(projected_price[N:])
    fig.add_trace(go.Scatter(
        x=proj_x, y=proj_y, mode='lines',
        name='🔮 FFT-Ridge Projektion (ab Stichtag)',
        line=dict(color='#089981', width=3)
    ))

    if len(peaks) > 0:
        fig.add_trace(go.Scatter(
            x=[future_times[p] for p in peaks], y=[future_curve[p] for p in peaks],
            mode='markers', name='Prognostiziertes Top ▼',
            marker=dict(color='#f23645', size=11, symbol='triangle-down')
        ))
    if len(troughs) > 0:
        fig.add_trace(go.Scatter(
            x=[future_times[t] for t in troughs], y=[future_curve[t] for t in troughs],
            mode='markers', name='Prognostizierter Boden ▲',
            marker=dict(color='#089981', size=11, symbol='triangle-up')
        ))

    fig.add_vline(x=effective_cutoff_ts.timestamp() * 1000, line_width=2, line_dash="dash", line_color="#f23645")
    fig.update_layout(
        template="plotly_dark", height=540,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

# ================= TAB 2: STATISTISCHER 20-STICHTAGE-BACKTEST =================
with tab_bt:
    st.subheader(f"📊 Echter Out-of-Sample Backtest über 20 historische Stichtage ({selected_coin}, {tf_choice})")
    st.caption(
        "Prüft objektiv, wie oft die Richtung über den gewählten Optimierungs-Horizont gestimmt hat – "
        "einmal für ALLE Marktphasen und einmal gefiltert auf echte Zyklus-Phasen (Kaufman ER ≤ Limit)."
    )

    col_bt1, col_bt2 = st.columns([1, 2])
    with col_bt1:
        bt_horizon = st.slider("Prüf-Horizont pro Stichtag (Kerzen)", min_value=3, max_value=25, value=opt_horizon, step=1)
    with col_bt2:
        st.write("")
        run_bt_btn = st.button("🧪 20-Stichtage-Backtest jetzt berechnen", type="primary", use_container_width=True)

    if run_bt_btn:
        with st.spinner("Führe rollierenden Out-of-Sample-Backtest aus..."):
            bt_df = run_rolling_oos_backtest(
                df_raw_full, lookback_bars, bt_horizon, min_period, max_period,
                active_num_comp, active_wls_focus, active_ridge_lambda, anchor_to_last,
                er_window, er_max_cycle, n_tests=20
            )
            st.session_state["last_oos_bt"] = bt_df

    if "last_oos_bt" in st.session_state and st.session_state["last_oos_bt"] is not None:
        bt_df = st.session_state["last_oos_bt"]
        all_acc = bt_df["_hit_num"].mean() * 100.0
        cyc_df = bt_df[bt_df["_cycle_ok"]]
        cyc_acc = cyc_df["_hit_num"].mean() * 100.0 if len(cyc_df) > 0 else 0.0
        avg_corr_all = bt_df["Korrelation (%)"].mean()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trefferquote (Alle Phasen)", f"{all_acc:.1f} %", f"{int(bt_df['_hit_num'].sum())} / {len(bt_df)} Stichtage")
        m2.metric("🛡️ Trefferquote (Nur Zyklus-Regime)", f"{cyc_acc:.1f} %", f"{len(cyc_df)} gefilterte Signale")
        m3.metric("Ø Kurven-Korrelation", f"{avg_corr_all:.1f} %", "Out-of-Sample")
        m4.metric("Filter-Effekt (Edge)", f"{cyc_acc - all_acc:+.1f} %", "Durch Kaufman-ER Filter")

        st.dataframe(
            bt_df.drop(columns=["_hit_num", "_cycle_ok"]),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Klicke oben auf den Button, um die echte statistische Trefferquote über 20 historische Zeitpunkte zu messen.")

# ================= TAB 3: TOP-DOWN TRICHTER =================
with tab_funnel:
    tf_macro, tf_meso, tf_micro = CASCADE_PRESETS[cascade_choice]
    st.subheader(
        f"🔭 Top-Down Trichter für {selected_coin} (`{tf_macro}` ➔ `{tf_meso}` ➔ `{tf_micro}`) "
        f"zum Stichtag `{cutoff_dt.strftime('%d.%m.%Y %H:%M UTC')}`"
    )

    mod_macro = compute_tf_continuous_projection(selected_coin, tf_macro, cutoff_dt, min_period, max_period, active_num_comp, active_wls_focus, active_ridge_lambda, fld_smooth)
    mod_meso  = compute_tf_continuous_projection(selected_coin, tf_meso,  cutoff_dt, min_period, max_period, active_num_comp, active_wls_focus, active_ridge_lambda, fld_smooth)
    mod_micro = compute_tf_continuous_projection(selected_coin, tf_micro, cutoff_dt, min_period, max_period, active_num_comp, active_wls_focus, active_ridge_lambda, fld_smooth)

    if mod_macro and mod_meso and mod_micro:
        macro_horizon_bars = 8
        total_hours = int(macro_horizon_bars * TF_CONFIG[tf_macro]["hours"])
        micro_step_hours = TF_CONFIG[tf_micro]["hours"]
        num_micro_steps = min(400, int(total_hours / micro_step_hours))

        now_anchor = mod_micro["t_last"]
        dt_micro = mod_micro["dt_bar"]

        grid_times = [now_anchor + dt_micro * k for k in range(-30, num_micro_steps + 1)]
        future_start_idx = 30

        w_macro_norm = evaluate_wave_normalized_at_timestamps(mod_macro, grid_times)
        w_meso_norm  = evaluate_wave_normalized_at_timestamps(mod_meso,  grid_times)
        w_micro_norm = evaluate_wave_normalized_at_timestamps(mod_micro, grid_times)

        mtf_confluence_wave = 0.40 * w_macro_norm + 0.35 * w_meso_norm + 0.25 * w_micro_norm

        fut_macro = w_macro_norm[future_start_idx:]
        fut_meso  = w_meso_norm[future_start_idx:]
        fut_micro = w_micro_norm[future_start_idx:]
        fut_times = grid_times[future_start_idx:]

        bars_per_macro = max(2, int(TF_CONFIG[tf_macro]["hours"] / micro_step_hours))
        bars_per_meso  = max(1, int(TF_CONFIG[tf_meso]["hours"] / micro_step_hours))

        m_peaks, _ = find_peaks(fut_macro, distance=bars_per_macro)
        m_troughs, _ = find_peaks(-fut_macro, distance=bars_per_macro)

        funnel_events = []
        pinpoint_markers = []

        micro_fld_val = mod_micro["fld_info"]["current_fld"]
        meso_fld_val  = mod_meso["fld_info"]["current_fld"]

        def pinpoint_macro_event(m_idx, is_top):
            half_win = max(2, bars_per_macro // 2)
            w_start = max(0, m_idx - half_win)
            w_end   = min(len(fut_times) - 1, m_idx + half_win)

            macro_window_str = f"{fut_times[w_start].strftime('%d.%m.')} – {fut_times[w_end].strftime('%d.%m.%Y')}"

            meso_slice = fut_meso[w_start : w_end + 1] if is_top else -fut_meso[w_start : w_end + 1]
            best_meso_idx = w_start + int(np.argmax(meso_slice))

            meso_half = max(1, bars_per_meso)
            m2_start = max(w_start, best_meso_idx - meso_half)
            m2_end   = min(w_end, best_meso_idx + meso_half)
            meso_day_str = f"{fut_times[best_meso_idx].strftime('%d.%m.%Y')} (±1 Tag)"

            combined_micro_slice = (
                (0.35 * fut_macro[m2_start:m2_end+1] + 0.35 * fut_meso[m2_start:m2_end+1] + 0.30 * fut_micro[m2_start:m2_end+1])
                if is_top else
                -(0.35 * fut_macro[m2_start:m2_end+1] + 0.35 * fut_meso[m2_start:m2_end+1] + 0.30 * fut_micro[m2_start:m2_end+1])
            )
            pin_idx = m2_start + int(np.argmax(combined_micro_slice))
            pin_time = fut_times[pin_idx]

            val_mac = fut_macro[pin_idx] if is_top else -fut_macro[pin_idx]
            val_mes = fut_meso[pin_idx]  if is_top else -fut_meso[pin_idx]
            val_mic = fut_micro[pin_idx] if is_top else -fut_micro[pin_idx]

            total_conf_score = round(
                0.40 * max(0.0, (val_mac + 100.0) / 2.0) +
                0.35 * max(0.0, (val_mes + 100.0) / 2.0) +
                0.25 * max(0.0, (val_mic + 100.0) / 2.0), 1
            )

            hours_away = round((pin_time - now_anchor).total_seconds() / 3600.0, 1)
            days_away = round(hours_away / 24.0, 1)

            pinpoint_markers.append({
                "time": pin_time,
                "y_val": mtf_confluence_wave[future_start_idx + pin_idx],
                "is_top": is_top,
                "label": f"{'▼ TOP' if is_top else '▲ BODEN'} ({pin_time.strftime('%d.%m. %H:%M')})"
            })

            op_sym = "<" if is_top else ">"
            fld_trigger_str = f"{tf_micro}-FLD {op_sym} {micro_fld_val:,.4g} | {tf_meso}-FLD {op_sym} {meso_fld_val:,.4g}"
            status_pin = "✅ Bereits vergangen" if pin_time <= now_utc else "🔮 Zukunft"

            return {
                "Richtung": "▼ SHORT (Zyklus-Top)" if is_top else "▲ LONG (Zyklus-Boden)",
                f"1. Makro-Zone ({tf_macro})": macro_window_str,
                f"2. Meso-Fokus ({tf_meso})": meso_day_str,
                f"3. Exakter {tf_micro} Pinpoint": pin_time.strftime("%d.%m.%Y %H:%M UTC"),
                "Status": status_pin,
                "FLD Bestätigung": fld_trigger_str,
                "Ab Stichtag": f"+{days_away}d ({int(hours_away)}h)",
                "3-TF Synchronisation": total_conf_score,
                "sort_hours": hours_away
            }

        for pk in m_peaks:
            funnel_events.append(pinpoint_macro_event(pk, is_top=True))
        for tr in m_troughs:
            funnel_events.append(pinpoint_macro_event(tr, is_top=False))

        if funnel_events:
            funnel_df = pd.DataFrame(funnel_events).sort_values(by="sort_hours").reset_index(drop=True)
            st.dataframe(
                funnel_df.drop(columns=["sort_hours"]),
                column_config={
                    "3-TF Synchronisation": st.column_config.ProgressColumn(
                        "Multi-TF Konfluenz", format="%.1f %%", min_value=0, max_value=100
                    )
                },
                use_container_width=True,
                hide_index=True
            )

        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=grid_times, y=w_macro_norm, mode='lines', name=f'1. Makro ({tf_macro})', line=dict(color='#3b82f6', width=2.5)))
        fig_f.add_trace(go.Scatter(x=grid_times, y=w_meso_norm, mode='lines', name=f'2. Meso ({tf_meso})', line=dict(color='#f59e0b', width=1.8, dash='dot')))
        fig_f.add_trace(go.Scatter(x=grid_times, y=w_micro_norm, mode='lines', name=f'3. Mikro ({tf_micro})', line=dict(color='#a855f7', width=1.2)))
        fig_f.add_trace(go.Scatter(x=grid_times, y=mtf_confluence_wave, mode='lines', name='⚡ 3-TF Summenwelle', line=dict(color='#089981', width=3)))

        for pm in pinpoint_markers:
            fig_f.add_trace(go.Scatter(
                x=[pm["time"]], y=[pm["y_val"]], mode='markers+text',
                text=[pm["label"]],
                textposition="top center" if pm["is_top"] else "bottom center",
                marker=dict(color='#f23645' if pm["is_top"] else '#089981', size=14, symbol='star'),
                showlegend=False
            ))

        fig_f.add_vline(x=now_anchor.timestamp() * 1000, line_width=2, line_dash="dash", line_color="#f23645")
        fig_f.add_hline(y=0, line_width=1, line_dash="dot", line_color="#4b5563")
        fig_f.update_layout(
            template="plotly_dark", height=460,
            yaxis_title="Normierte Zyklus-Phase (-100% bis +100%)",
            yaxis=dict(range=[-125, 125]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_f, use_container_width=True)

# ================= TAB 4: WENDEPUNKTE & REALITÄTS-CHECK =================
with tab1:
    st.markdown(f"##### 🎯 Prognostizierte Wendepunkte ab Stichtag (`{effective_cutoff_ts.strftime('%d.%m.%Y %H:%M')}`)")
    if turning_points:
        df_tp = pd.DataFrame(turning_points).sort_values(by="Kerzen entfernt").drop(columns=["Kerzen entfernt"])
        st.dataframe(
            df_tp,
            column_config={
                "Cluster-Stärke (%)": st.column_config.ProgressColumn(
                    "Cluster-Synchronisation", format="%.1f %%", min_value=0, max_value=100
                )
            },
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Keine klaren Wendepunkte im gewählten Horizont erkannt.")

# ================= TAB 5: MULTI-COIN SCANNER =================
with tab_scan:
    st.markdown(f"##### 🌐 Multi-Coin Scanner mit Regime-Filter ({tf_choice})")
    col_s1, col_s2 = st.columns([1, 2])
    with col_s1:
        num_scan_coins = st.slider("Anzahl zu scannender Coins", min_value=5, max_value=len(ALL_COINS), value=15, step=5)
    with col_s2:
        st.write("")
        start_scan = st.button("🚀 Alle Coins scannen & nach Zyklus-Qualität ranken", type="primary", use_container_width=True)

    if start_scan:
        scan_list = ALL_COINS[:num_scan_coins]
        scan_rows = []
        prog_text = st.empty()
        prog_bar = st.progress(0)
        tv_tf_code = TF_CONFIG[tf_choice]["tv"]

        for idx_c, c_sym in enumerate(scan_list):
            prog_text.text(f"Analysiere ({idx_c + 1}/{len(scan_list)}): {c_sym} ({tf_choice}) ...")
            try:
                df_c_full = fetch_candles(c_sym, tf_choice)
                if df_c_full is not None:
                    df_c = df_c_full[df_c_full.index <= cutoff_dt].copy()
                    if len(df_c) >= lookback_bars + opt_horizon + 15:
                        best_c_row, _ = run_multi_window_optimizer(
                            df_c['Close'].values, lookback_bars, opt_horizon,
                            min_period, max_period, anchor_to_last, n_windows=4
                        )

                        c_live_df = df_c.iloc[-lookback_bars:]
                        c_live_prices = c_live_df['Close'].values
                        c_er, _ = compute_kaufman_er(c_live_prices, window=er_window)
                        c_dom_p, c_snr, c_live_peaks, _, _ = detect_cycles_fft(
                            c_live_prices, min_period, max_period, max_comp=6
                        )

                        opt_n = int(best_c_row["Zyklen"])
                        opt_w = float(best_c_row["WLS-Fokus"])
                        opt_r = float(best_c_row["Ridge-L2"])

                        c_proj, _, _, c_specs, _ = fit_ridge_cycle_model(
                            c_live_prices, c_live_peaks[:opt_n], forecast_bars, opt_w, opt_r, anchor_to_last
                        )
                        c_fld = compute_hurst_fld(c_live_df, c_dom_p, smooth_len=fld_smooth)

                        c_fut_curve = c_proj[len(c_live_prices):]
                        c_tstep = c_live_df.index[-1] - c_live_df.index[-2]
                        c_ftimes = [c_live_df.index[-1] + c_tstep * (k + 1) for k in range(forecast_bars)]

                        c_pk, _ = find_peaks(c_fut_curve, distance=2)
                        c_tr, _ = find_peaks(-c_fut_curve, distance=2)

                        next_events = []
                        for p_i in c_pk:
                            drv_i = analyze_turning_point_drivers(len(c_live_prices) + p_i, True, c_specs)
                            next_events.append((int(p_i + 1), f"▼ TOP +{p_i+1}b ({c_ftimes[p_i].strftime('%d.%m.')}) | Sync {drv_i['sync_score']}%"))
                        for t_i in c_tr:
                            drv_i = analyze_turning_point_drivers(len(c_live_prices) + t_i, False, c_specs)
                            next_events.append((int(t_i + 1), f"▲ BODEN +{t_i+1}b ({c_ftimes[t_i].strftime('%d.%m.')}) | Sync {drv_i['sync_score']}%"))

                        next_events.sort(key=lambda x: x[0])
                        next_turn_str = next_events[0][1] if next_events else "—"

                        fld_state_short = f"{'🟢 >' if c_fld['above_fld'] else '🔴 <'} {c_fld['current_fld']:,.4g}"
                        tv_link = f"https://www.tradingview.com/chart/?symbol=BYBIT:{c_sym}USDT.P&interval={tv_tf_code}"
                        regime_badge = "🟢 Zyklus" if c_er <= er_max_cycle else "🔴 Trend"

                        scan_rows.append({
                            "Symbol": f"{c_sym}USDT.P",
                            "Regime": f"{regime_badge} ({c_er:.2f})",
                            "Multi-Win Score": float(best_c_row["Gesamt-Score"]),
                            "Horizont-Treffer (%)": float(best_c_row["Horizont-Treffer (%)"]),
                            "Dom. Zyklus": f"{c_dom_p}b (SNR {c_snr:.0f}%)",
                            "FLD Level": fld_state_short,
                            "Nächster Wendepunkt": next_turn_str,
                            "TradingView": tv_link
                        })
            except Exception:
                pass
            prog_bar.progress((idx_c + 1) / len(scan_list))
            time.sleep(0.03)

        prog_text.empty()
        prog_bar.empty()

        if scan_rows:
            st.session_state["last_scan_df"] = pd.DataFrame(scan_rows).sort_values(
                by="Multi-Win Score", ascending=False
            ).reset_index(drop=True)

    if "last_scan_df" in st.session_state:
        st.dataframe(
            st.session_state["last_scan_df"],
            column_config={
                "Multi-Win Score": st.column_config.ProgressColumn("Multi-Window Score", format="%.1f", min_value=0, max_value=100),
                "TradingView": st.column_config.LinkColumn("Chart", display_text="Chart öffnen ↗")
            },
            use_container_width=True,
            hide_index=True
        )

# ================= TAB 6: MULTI-WINDOW OPTIMIZER RANKING =================
with tab_opt:
    st.markdown(f"##### 🏆 Multi-Window Parameter-Ranking für {selected_coin} (gemittelt über 5 rollierende Fenster)")
    if opt_df is not None:
        st.dataframe(
            opt_df.head(15),
            column_config={
                "Gesamt-Score": st.column_config.ProgressColumn("Gesamt-Score", format="%.1f", min_value=0, max_value=100)
            },
            use_container_width=True,
            hide_index=True
        )

# ================= TAB 7: EINZELWELLEN & FFT-SPEKTRUM =================
with tab2:
    c_w1, c_w2 = st.columns(2)
    with c_w1:
        st.markdown("##### Isolierte Zykluswellen (% Abweichung vom Trend)")
        fig_waves = go.Figure()
        for w_name, w_vals in wave_dict.items():
            fig_waves.add_trace(go.Scatter(x=all_times, y=w_vals, mode='lines', name=w_name))
        fig_waves.add_vline(x=effective_cutoff_ts.timestamp() * 1000, line_dash="dash", line_color="#f23645")
        fig_waves.update_layout(template="plotly_dark", height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_waves, use_container_width=True)
    with c_w2:
        st.markdown("##### Log-Detrended FFT-Spektrum (Hanning-Fenster)")
        spec_df = pd.DataFrame({"Periode": spec_periods, "Relative Power": spec_scores * 100.0})
        active_int = [int(round(p)) for p in active_periods]
        bar_colors = ["#089981" if p in active_int else "#2a2e39" for p in spec_df["Periode"]]
        fig_spec = go.Figure(go.Bar(x=spec_df["Periode"], y=spec_df["Relative Power"], marker_color=bar_colors))
        fig_spec.update_layout(template="plotly_dark", height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_spec, use_container_width=True)
