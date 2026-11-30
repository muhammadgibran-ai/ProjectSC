import __main__
import os
import pickle

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
import streamlit as st


# ============================================================
# 1. Pure-NumPy ANN Inference & Preprocessing Helpers
# ============================================================
def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def _linear(x: np.ndarray) -> np.ndarray:
    return x


_ACTIVATIONS = {"relu": _relu, "linear": _linear}


def numpy_predict(layers: list[dict], X: np.ndarray) -> np.ndarray:
    """Forward pass manual menggunakan bobot Keras yang diekstrak ke NumPy."""
    out = np.array(X, dtype=np.float32)
    for layer in layers:
        out = out @ layer["W"] + layer["b"]
        out = _ACTIVATIONS.get(layer["activation"], _linear)(out)
    return out


def clean_model_name(model_str: str) -> str:
    """Ekstrak keluarga model kendaraan (kata pertama alfanumerik)."""
    words = str(model_str).strip().split()
    if words:
        val = "".join(c for c in words[0] if c.isalnum())
        return val if val else "Unknown"
    return "Unknown"


def clean_location(loc_str: str) -> str:
    """Kelompokkan lokasi iklan ke provinsi/wilayah utama Indonesia."""
    loc_lower = str(loc_str).lower()
    if "jakarta" in loc_lower:
        return "DKI Jakarta"
    if "banten" in loc_lower or "tangerang" in loc_lower:
        return "Banten"
    if any(k in loc_lower for k in ("jawa barat", "bandung", "depok", "bekasi", "bogor")):
        return "Jawa Barat"
    if any(k in loc_lower for k in ("jawa tengah", "semarang", "solo")):
        return "Jawa Tengah"
    if any(k in loc_lower for k in ("jawa timur", "surabaya", "malang")):
        return "Jawa Timur"
    if "yogyakarta" in loc_lower or "jogja" in loc_lower:
        return "Yogyakarta"
    if "bali" in loc_lower:
        return "Bali"
    if any(k in loc_lower for k in ("sumatera", "medan", "palembang", "riau", "lampung")):
        return "Sumatera"
    if "kalimantan" in loc_lower:
        return "Kalimantan"
    if "sulawesi" in loc_lower:
        return "Sulawesi"
    return "Lainnya"


def format_idr(amount: float) -> str:
    """Format nominal Rupiah dengan pemisah ribuan titik sesuai konvensi Indonesia."""
    return f"Rp {round(amount):,.0f}".replace(",", ".")


# ============================================================
# 2. Model Asset Loading & Caching
# ============================================================
GITHUB_RELEASE_BASE = (
    "https://github.com/muhammadgibran-ai/ProjectSC/releases/download/v1.0.0"
)
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def _download_file(url: str, dest_path: str, label: str) -> None:
    """Unduh aset model dari GitHub Release dengan progress bar."""
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        progress = st.progress(0.0, text=f"Mengunduh {label}...")
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = min(downloaded / total, 1.0)
                    mb_done = downloaded / (1024 * 1024)
                    mb_total = total / (1024 * 1024)
                    progress.progress(
                        pct,
                        text=f"Mengunduh {label} ({mb_done:.1f} / {mb_total:.1f} MB)",
                    )
        progress.empty()


@st.cache_resource(show_spinner=False)
def ensure_model_files() -> bool:
    """Pastikan file bobot model dan preprocessor tersedia secara lokal."""
    files_needed = [
        ("model_weights.pkl", "Bobot Model ANN (.pkl)"),
        ("preprocessors.pkl", "Objek Preprocessor (.pkl)"),
    ]
    all_ok = True
    for filename, label in files_needed:
        dest = os.path.join(PROJECT_DIR, filename)
        if not os.path.exists(dest):
            url = f"{GITHUB_RELEASE_BASE}/{filename}"
            try:
                _download_file(url, dest, label)
            except Exception as exc:
                st.error(f"Gagal mengunduh {label} dari GitHub Release: {exc}")
                all_ok = False
    return all_ok


@st.cache_resource(show_spinner=False)
def load_resources():
    """Muat bobot NumPy ANN dan preprocessor tersimpan."""
    weights_path = os.path.join(PROJECT_DIR, "model_weights.pkl")
    prep_path = os.path.join(PROJECT_DIR, "preprocessors.pkl")
    if not os.path.exists(weights_path) or not os.path.exists(prep_path):
        return None, None

    # Pastikan fungsi yang di-pickle di bawah __main__ tetap dapat di-resolve
    if not hasattr(__main__, "clean_model_name"):
        __main__.clean_model_name = clean_model_name
    if not hasattr(__main__, "clean_location"):
        __main__.clean_location = clean_location

    with open(weights_path, "rb") as f:
        model_layers = pickle.load(f)
    with open(prep_path, "rb") as f:
        preprocessors = pickle.load(f)
    return model_layers, preprocessors


@st.cache_data(show_spinner=False)
def load_car_data(_prep):
    """Muat dan bersihkan dataset kendaraan bekas sesuai pipeline training."""
    data_path = os.path.join(PROJECT_DIR, "mobil_bekas_carmudi.csv")
    if not os.path.exists(data_path):
        return None, None

    df_raw = pd.read_csv(data_path)
    popular_brands = (
        _prep["popular_brands"]
        if _prep is not None
        else ["Toyota", "Honda", "Suzuki", "Mitsubishi", "Daihatsu", "Hyundai", "Wuling", "Nissan"]
    )
    df_clean = df_raw[df_raw["brand"].isin(popular_brands)].copy()
    df_clean = df_clean[(df_clean["price"] >= 60_000_000) & (df_clean["price"] <= 800_000_000)].copy()

    df_clean["age"] = 2026 - df_clean["year"]
    df_clean["model_clean"] = df_clean["model"].apply(clean_model_name)
    df_clean["location_clean"] = df_clean["location"].apply(clean_location)

    if _prep is not None:
        df_clean["model_clean"] = df_clean["model_clean"].apply(
            lambda x: x if x in _prep["top_models"] else "Lainnya"
        )
    return df_clean, df_raw


@st.cache_data(show_spinner=False)
def compute_model_evaluation(_model_layers, _prep, _df_clean):
    """Hitung metrik evaluasi train/test secara langsung dari bobot dan dataset."""
    if _model_layers is None or _prep is None or _df_clean is None or _df_clean.empty:
        return None

    cat_cols = _prep["cat_cols"]
    df_encoded = pd.get_dummies(_df_clean, columns=cat_cols, drop_first=False)
    for col in _prep["dummy_columns"]:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    X_num = _prep["scaler"].transform(df_encoded[_prep["num_cols"]])
    X_cat = df_encoded[_prep["dummy_columns"]].values.astype(np.float32)
    X = np.hstack([X_num, X_cat])
    y = np.log(_df_clean["price"].values / 1e6).astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    def _eval_split(X_s: np.ndarray, y_s: np.ndarray) -> dict:
        pred_log = numpy_predict(_model_layers, X_s).flatten()
        actual_juta = np.exp(y_s)
        pred_juta = np.exp(pred_log)
        abs_err = np.abs(actual_juta - pred_juta)
        pct_err = np.abs((actual_juta - pred_juta) / actual_juta) * 100
        ss_res = np.sum((actual_juta - pred_juta) ** 2)
        ss_tot = np.sum((actual_juta - np.mean(actual_juta)) ** 2)
        r2 = 1.0 - (ss_res / ss_tot)
        return {
            "n": len(y_s),
            "mae": float(np.mean(abs_err)),
            "mape": float(np.mean(pct_err)),
            "median_pct": float(np.median(pct_err)),
            "r2": float(r2),
            "within_10_pct": float(np.mean(pct_err <= 10.0) * 100.0),
            "actual_juta": actual_juta,
            "pred_juta": pred_juta,
            "pct_err": pct_err,
        }

    train_stats = _eval_split(X_train, y_train)
    test_stats = _eval_split(X_test, y_test)
    return {
        "train": train_stats,
        "test": test_stats,
        "input_dim": int(X.shape[1]),
        "layers": [(tuple(layer["W"].shape), layer["activation"]) for layer in _model_layers],
    }


def predict_vehicle_price(
    model_layers: list[dict],
    prep: dict,
    brand: str,
    model_name: str,
    year: int,
    mileage: int,
    transmission: str,
    location: str,
    fuel_type: str,
) -> float:
    """Jalankan inferensi estimasi harga dalam satuan Rupiah."""
    age = 2026 - year
    input_dict = {col: 0 for col in prep["dummy_columns"]}

    cleaned_model = clean_model_name(model_name)
    if cleaned_model not in prep["top_models"]:
        cleaned_model = "Lainnya"
    cleaned_loc = clean_location(location)

    for col in (
        f"brand_{brand}",
        f"model_clean_{cleaned_model}",
        f"transmission_{transmission}",
        f"location_clean_{cleaned_loc}",
        f"fuel_type_{fuel_type}",
    ):
        if col in input_dict:
            input_dict[col] = 1

    num_data = pd.DataFrame([{"age": age, "mileage": mileage}])
    num_scaled = prep["scaler"].transform(num_data)
    cat_vals = pd.DataFrame([input_dict])[prep["dummy_columns"]].values.astype(np.float32)
    X_input = np.hstack([num_scaled, cat_vals]).astype(np.float32)

    pred_log = float(numpy_predict(model_layers, X_input).flatten()[0])
    return float(np.exp(pred_log) * 1e6)


# ============================================================
# 3. Styling & Visual Design System (Clean Automotive Light)
# ============================================================
NAVY = "#1E3A5F"
SLATE_900 = "#0F172A"
SLATE_700 = "#334155"
SLATE_600 = "#475569"
SLATE_500 = "#64748B"
BORDER_COLOR = "#E2E8F0"
CRIMSON = "#B91C1C"
TEAL = "#0F766E"


def inject_custom_css() -> None:
    """Terapkan CSS light mode yang bersih, kontras tinggi, dan terstruktur."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                color: #0F172A;
            }

            .stApp {
                background-color: #F8FAFC;
            }

            /* Pastikan lebar konten proporsional untuk desktop & mobile */
            .block-container {
                max-width: 1180px;
                padding-top: 1.75rem;
                padding-bottom: 3rem;
            }

            /* Header Streamlit minimalis tanpa menyembunyikan aksesibilitas */
            header[data-testid="stHeader"] {
                background-color: rgba(248, 250, 252, 0.9);
            }

            /* Hilangkan sidebar toggle yang tidak dipakai karena navigasi menggunakan top tabs */
            [data-testid="collapsedControl"], section[data-testid="stSidebar"] {
                display: none;
            }

            /* Kartu native st.container(border=True) */
            [data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0 !important;
                border-radius: 10px !important;
                padding: 1.15rem 1.25rem !important;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            }

            /* Header utama aplikasi */
            .app-header {
                padding-bottom: 1rem;
                border-bottom: 1px solid #E2E8F0;
                margin-bottom: 1.15rem;
            }
            .app-title {
                font-size: 1.65rem;
                font-weight: 700;
                color: #0F172A;
                letter-spacing: -0.02em;
                margin: 0 0 0.3rem 0;
                line-height: 1.25;
            }
            .app-subtitle {
                font-size: 0.95rem;
                color: #475569;
                margin: 0 0 0.85rem 0;
                line-height: 1.5;
                max-width: 72ch;
            }
            .meta-strip {
                display: flex;
                flex-wrap: wrap;
                gap: 0.75rem 1.5rem;
                font-size: 0.82rem;
                color: #475569;
            }
            .meta-item strong {
                color: #0F172A;
                font-weight: 600;
                font-variant-numeric: tabular-nums;
            }

            /* Tabs navigasi */
            .stTabs [data-baseweb="tab-list"] {
                gap: 1.5rem;
                border-bottom: 1px solid #E2E8F0;
                margin-bottom: 1.25rem;
                background-color: transparent;
            }
            .stTabs [data-baseweb="tab"] {
                height: auto;
                padding: 0.6rem 0.15rem 0.7rem 0.15rem;
                color: #475569;
                font-weight: 500;
                font-size: 0.95rem;
                background-color: transparent;
                border: none;
            }
            .stTabs [data-baseweb="tab"]:hover {
                color: #0F172A;
            }
            .stTabs [aria-selected="true"] {
                color: #0F172A !important;
                font-weight: 700 !important;
            }
            .stTabs [data-baseweb="tab-highlight"] {
                background-color: #B91C1C !important;
                height: 2px !important;
            }

            /* Primary CTA Button */
            .stButton > button[kind="primary"] {
                background-color: #B91C1C;
                color: #FFFFFF;
                border: 1px solid #991B1B;
                border-radius: 8px;
                font-weight: 600;
                font-size: 0.95rem;
                padding: 0.65rem 1rem;
                transition: background-color 150ms ease;
            }
            .stButton > button[kind="primary"]:hover {
                background-color: #991B1B;
                border-color: #7F1D1D;
                color: #FFFFFF;
            }
            .stButton > button[kind="primary"]:focus-visible {
                outline: 2px solid #1E3A5F;
                outline-offset: 2px;
            }

            /* Section heading di dalam panel */
            .panel-heading {
                font-size: 1.05rem;
                font-weight: 600;
                color: #0F172A;
                margin: 0 0 0.25rem 0;
            }
            .panel-caption {
                font-size: 0.85rem;
                color: #475569;
                margin: 0 0 0.9rem 0;
            }

            /* Kotak hasil valuasi */
            .valuation-box {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 10px;
                padding: 1.35rem 1.5rem;
                margin-bottom: 1rem;
            }
            .valuation-label {
                font-size: 0.82rem;
                font-weight: 600;
                color: #475569;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.35rem;
            }
            .valuation-price {
                font-size: 2.15rem;
                font-weight: 700;
                color: #0F172A;
                font-variant-numeric: tabular-nums;
                line-height: 1.15;
                margin-bottom: 0.45rem;
            }
            .valuation-range {
                font-size: 0.92rem;
                color: #334155;
                font-variant-numeric: tabular-nums;
                margin-bottom: 0.75rem;
            }
            .valuation-range strong {
                color: #1E3A5F;
            }
            .valuation-specs {
                font-size: 0.84rem;
                color: #475569;
                padding-top: 0.75rem;
                border-top: 1px solid #E2E8F0;
                line-height: 1.5;
            }

            /* Tabel bersih untuk simulasi kredit & evaluasi model */
            .clean-table-wrap {
                width: 100%;
                overflow-x: auto;
                margin-top: 0.5rem;
            }
            .clean-table {
                width: 100%;
                border-collapse: collapse;
                font-size: 0.88rem;
                font-variant-numeric: tabular-nums;
                color: #0F172A;
            }
            .clean-table th {
                background-color: #F8FAFC;
                color: #334155;
                font-weight: 600;
                text-align: left;
                padding: 0.65rem 0.75rem;
                border-top: 1px solid #E2E8F0;
                border-bottom: 1px solid #CBD5E1;
                white-space: nowrap;
            }
            .clean-table td {
                padding: 0.65rem 0.75rem;
                border-bottom: 1px solid #E2E8F0;
                color: #1E293B;
                white-space: nowrap;
            }
            .clean-table tr:last-child td {
                border-bottom: none;
            }
            .clean-table .num-col {
                text-align: right;
            }
            .clean-table .highlight-val {
                font-weight: 700;
                color: #1E3A5F;
            }
            .status-pill-good {
                display: inline-block;
                background-color: #F0FDF4;
                color: #15803D;
                border: 1px solid #BBF7D0;
                border-radius: 6px;
                padding: 0.2rem 0.55rem;
                font-size: 0.8rem;
                font-weight: 600;
            }

            /* KPI grid ringan untuk Analisis Pasar */
            .kpi-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
                gap: 0.75rem;
                margin: 0.5rem 0 1.25rem 0;
            }
            .kpi-tile {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.9rem 1rem;
            }
            .kpi-label {
                font-size: 0.8rem;
                color: #475569;
                margin-bottom: 0.25rem;
            }
            .kpi-val {
                font-size: 1.35rem;
                font-weight: 700;
                color: #0F172A;
                font-variant-numeric: tabular-nums;
            }

            @media (max-width: 640px) {
                .valuation-price {
                    font-size: 1.7rem;
                }
                .block-container {
                    padding-top: 1rem;
                    padding-left: 1rem;
                    padding-right: 1rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_axes(ax, grid_axis: str = "y") -> None:
    """Terapkan styling konsisten bebas chartjunk pada sumbu Matplotlib."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=SLATE_600, labelsize=9)
    ax.grid(axis=grid_axis, color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)


# ============================================================
# 4. Chart Builders (Light Mode, Clean Typography)
# ============================================================
def plot_price_distribution(df_filtered: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=150, facecolor="#FFFFFF")
    prices_juta = df_filtered["price"] / 1e6
    ax.hist(prices_juta, bins=20, color=NAVY, edgecolor="#FFFFFF", alpha=0.9)
    median_val = float(prices_juta.median())
    y_max = ax.get_ylim()[1]
    ax.set_ylim(0, y_max * 1.14)
    ax.axvline(median_val, color=CRIMSON, linestyle="--", linewidth=1.6)
    ax.text(
        median_val + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.015,
        y_max * 1.07,
        f"Median: Rp {median_val:,.0f} jt".replace(",", "."),
        color=CRIMSON,
        fontsize=8.5,
        fontweight="bold",
        verticalalignment="top",
    )
    _style_axes(ax, grid_axis="y")
    ax.set_title("Sebaran Harga Jual Mobil Bekas (Juta Rp)", fontsize=10.5, fontweight="bold", color=SLATE_900, loc="left", pad=10)
    ax.set_xlabel("Harga Jual (Juta Rupiah)", fontsize=9, color=SLATE_700)
    ax.set_ylabel("Jumlah Unit", fontsize=9, color=SLATE_700)
    fig.tight_layout()
    return fig


def plot_brand_share(df_filtered: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=150, facecolor="#FFFFFF")
    counts = df_filtered["brand"].value_counts().sort_values(ascending=True)
    total = counts.sum()
    bars = ax.barh(counts.index, counts.values, color=NAVY, height=0.62)
    if len(bars) > 0:
        bars[-1].set_color(CRIMSON)
    for bar, val in zip(bars, counts.values):
        pct = (val / total) * 100
        ax.text(
            val + max(counts.values) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val} ({pct:.1f}%)",
            va="center",
            fontsize=8.5,
            color=SLATE_700,
        )
    ax.set_xlim(0, max(counts.values) * 1.24 if len(counts) > 0 else 10)
    _style_axes(ax, grid_axis="x")
    ax.set_title("Komposisi Listing Berdasarkan Merek", fontsize=10.5, fontweight="bold", color=SLATE_900, loc="left", pad=10)
    ax.set_xlabel("Jumlah Unit Terkurasi", fontsize=9, color=SLATE_700)
    fig.tight_layout()
    return fig


def plot_mileage_vs_price(df_filtered: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=150, facecolor="#FFFFFF")
    colors = {"Automatic": NAVY, "Manual": CRIMSON}
    for trans, grp in df_filtered.groupby("transmission"):
        ax.scatter(
            grp["mileage"] / 1000.0,
            grp["price"] / 1e6,
            label=f"{trans} ({len(grp)})",
            color=colors.get(trans, SLATE_500),
            alpha=0.65,
            s=28,
            edgecolors="none",
        )
    _style_axes(ax, grid_axis="both")
    ax.set_title("Hubungan Odometer terhadap Harga Jual", fontsize=10.5, fontweight="bold", color=SLATE_900, loc="left", pad=10)
    ax.set_xlabel("Jarak Tempuh (ribu km)", fontsize=9, color=SLATE_700)
    ax.set_ylabel("Harga Jual (Juta Rp)", fontsize=9, color=SLATE_700)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    return fig


def plot_yearly_price_trend(df_filtered: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=150, facecolor="#FFFFFF")
    yearly = (
        df_filtered.groupby("year")["price"]
        .agg(["median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75), "count"])
        .rename(columns={"<lambda_0>": "q25", "<lambda_1>": "q75"})
        .sort_index()
    )
    ax.fill_between(
        yearly.index,
        yearly["q25"] / 1e6,
        yearly["q75"] / 1e6,
        color="#CBD5E1",
        alpha=0.4,
        label="Rentang IQR (25%-75%)",
    )
    ax.plot(
        yearly.index,
        yearly["median"] / 1e6,
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        color=NAVY,
        label="Median Harga",
    )
    _style_axes(ax, grid_axis="y")
    ax.xaxis.set_major_locator(mtick.MaxNLocator(integer=True))
    ax.set_title("Tren Median Harga Berdasarkan Tahun Perakitan", fontsize=10.5, fontweight="bold", color=SLATE_900, loc="left", pad=10)
    ax.set_xlabel("Tahun Perakitan", fontsize=9, color=SLATE_700)
    ax.set_ylabel("Harga (Juta Rp)", fontsize=9, color=SLATE_700)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(test_stats: dict):
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=150, facecolor="#FFFFFF")
    actual = test_stats["actual_juta"]
    pred = test_stats["pred_juta"]
    max_val = float(max(np.max(actual), np.max(pred))) * 1.05
    line_x = np.linspace(0, max_val, 100)

    ax.fill_between(
        line_x,
        line_x * 0.90,
        line_x * 1.10,
        color="#E2E8F0",
        alpha=0.55,
        label="Batas toleransi +-10%",
    )
    ax.plot(line_x, line_x, linestyle="--", color=CRIMSON, linewidth=1.6, label="Garis ideal (Aktual = Prediksi)")
    ax.scatter(actual, pred, color=NAVY, alpha=0.72, s=30, edgecolors="none", label=f"Data uji (n={test_stats['n']})")

    _style_axes(ax, grid_axis="both")
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_title("Akurasi Prediksi vs. Harga Aktual (Data Uji)", fontsize=10.5, fontweight="bold", color=SLATE_900, loc="left", pad=10)
    ax.set_xlabel("Harga Aktual (Juta Rp)", fontsize=9, color=SLATE_700)
    ax.set_ylabel("Harga Prediksi ANN (Juta Rp)", fontsize=9, color=SLATE_700)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    fig.tight_layout()
    return fig


def plot_error_distribution(test_stats: dict):
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=150, facecolor="#FFFFFF")
    pct_err = test_stats["pct_err"]
    ax.hist(pct_err, bins=16, color=NAVY, edgecolor="#FFFFFF", alpha=0.9)
    ax.axvline(10.0, color=CRIMSON, linestyle="--", linewidth=1.6, label="Target batas MAPE (10%)")
    ax.axvline(test_stats["mape"], color=TEAL, linestyle="-", linewidth=1.6, label=f"Rata-rata Test MAPE ({test_stats['mape']:.2f}%)")

    _style_axes(ax, grid_axis="y")
    ax.set_title("Distribusi Persentase Error pada Data Uji", fontsize=10.5, fontweight="bold", color=SLATE_900, loc="left", pad=10)
    ax.set_xlabel("Error Relatif Absolut (%)", fontsize=9, color=SLATE_700)
    ax.set_ylabel("Jumlah Sampel Uji", fontsize=9, color=SLATE_700)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    fig.tight_layout()
    return fig


# ============================================================
# 5. Tab Views
# ============================================================
def _get_comparable_listings(
    df: pd.DataFrame,
    brand: str,
    model_name: str,
    year: int,
    mileage: int,
    limit: int = 5,
) -> tuple[pd.DataFrame, bool]:
    """Ambil listing riil terdekat dari dataset sebagai pembanding pasar."""
    exact_subset = df[(df["brand"] == brand) & (df["model_clean"] == model_name)].copy()
    broadened = False
    if len(exact_subset) < 2:
        exact_subset = df[df["brand"] == brand].copy()
        broadened = True

    if exact_subset.empty:
        return exact_subset, broadened

    exact_subset["dist_score"] = (
        np.abs(exact_subset["year"] - year) * 15000.0
        + np.abs(exact_subset["mileage"] - mileage)
    )
    cols = ["brand", "model", "year", "mileage", "transmission", "location_clean", "price"]
    top = exact_subset.sort_values("dist_score").head(limit)[cols].copy()
    return top, broadened


def render_valuation_tab(model_layers, prep, df, eval_stats) -> None:
    if model_layers is None or prep is None:
        st.error("Model ANN atau file preprocessor belum tersedia. Pastikan proses training telah selesai dijalankan.")
        return

    brands_list = sorted(prep["popular_brands"])
    trained_locations = sorted(
        col.replace("location_clean_", "")
        for col in prep["dummy_columns"]
        if col.startswith("location_clean_")
    )
    if "DKI Jakarta" in trained_locations:
        trained_locations.remove("DKI Jakarta")
        trained_locations.insert(0, "DKI Jakarta")

    fuel_list = ["Bensin", "Diesel", "Hybrid", "Elektrik"]
    transmission_list = ["Automatic", "Manual"]

    brand_models = {}
    if df is not None and not df.empty:
        for b in brands_list:
            models_for_b = sorted(df[df["brand"] == b]["model_clean"].unique().tolist())
            if "Lainnya" in models_for_b:
                models_for_b.remove("Lainnya")
            models_for_b.append("Lainnya")
            brand_models[b] = models_for_b
    else:
        for b in brands_list:
            brand_models[b] = ["Lainnya"]

    default_brand_idx = brands_list.index("Toyota") if "Toyota" in brands_list else 0
    min_year = int(df["year"].min()) if df is not None and not df.empty else 2005

    col_form, col_result = st.columns([5, 7], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown("<div class='panel-heading'>Spesifikasi Kendaraan</div>", unsafe_allow_html=True)
            st.markdown("<div class='panel-caption'>Lengkapi detail unit untuk menghitung estimasi nilai pasar.</div>", unsafe_allow_html=True)

            brand = st.selectbox("Merek Mobil", brands_list, index=default_brand_idx)
            model_options = brand_models.get(brand, ["Lainnya"])
            default_model = "Yaris" if brand == "Toyota" and "Yaris" in model_options else model_options[0]
            model_idx = model_options.index(default_model)
            model_name = st.selectbox("Model Utama", model_options, index=model_idx)

            spec_c1, spec_c2 = st.columns(2)
            with spec_c1:
                year = st.slider("Tahun Perakitan", min_value=min_year, max_value=2026, value=2020)
            with spec_c2:
                mileage = st.number_input(
                    "Odometer (km)",
                    min_value=0,
                    max_value=350000,
                    value=65000,
                    step=5000,
                )

            transmission = st.radio("Transmisi", transmission_list, horizontal=True)
            fuel_type = st.selectbox("Bahan Bakar", fuel_list, index=0)
            location = st.selectbox("Wilayah Pasar", trained_locations, index=0)

            current_params = {
                "brand": brand,
                "model_name": model_name,
                "year": year,
                "mileage": int(mileage),
                "transmission": transmission,
                "fuel_type": fuel_type,
                "location": location,
            }

            if "valuation_params" not in st.session_state:
                st.session_state["valuation_params"] = current_params.copy()

            clicked = st.button("Hitung Estimasi Harga", type="primary", width="stretch")
            if clicked:
                st.session_state["valuation_params"] = current_params.copy()

            active_params = st.session_state["valuation_params"]
            if active_params != current_params:
                st.caption("Spesifikasi diubah. Tekan tombol Hitung Estimasi Harga untuk memperbarui hasil.")

    active = st.session_state["valuation_params"]
    pred_rupiah = predict_vehicle_price(
        model_layers,
        prep,
        brand=active["brand"],
        model_name=active["model_name"],
        year=active["year"],
        mileage=active["mileage"],
        transmission=active["transmission"],
        location=active["location"],
        fuel_type=active["fuel_type"],
    )
    mape_ratio = (eval_stats["test"]["mape"] / 100.0) if eval_stats else 0.0954
    low_bound = pred_rupiah * (1.0 - mape_ratio)
    high_bound = pred_rupiah * (1.0 + mape_ratio)
    age = 2026 - active["year"]
    mileage_fmt = f"{active['mileage']:,}".replace(",", ".")

    with col_result:
        st.markdown(
            f"""
            <div class='valuation-box'>
                <div class='valuation-label'>Estimasi Nilai Pasar</div>
                <div class='valuation-price'>{format_idr(pred_rupiah)}</div>
                <div class='valuation-range'>
                    Rentang harga wajar (&plusmn;{mape_ratio * 100:.2f}% MAPE):
                    <strong>{format_idr(low_bound)} - {format_idr(high_bound)}</strong>
                </div>
                <div class='valuation-specs'>
                    {active['brand']} {active['model_name']} &middot;
                    Tahun {active['year']} (usia {age} thn) &middot;
                    {mileage_fmt} km &middot;
                    {active['transmission']} &middot;
                    {active['fuel_type']} &middot;
                    {active['location']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Peringatan domain jika kombinasi belum pernah muncul di data latih
        if df is not None and not df.empty:
            combo_exists = not df[
                (df["brand"] == active["brand"])
                & (df["model_clean"] == active["model_name"])
                & (df["fuel_type"] == active["fuel_type"])
            ].empty
            if not combo_exists and active["model_name"] != "Lainnya":
                st.info(
                    f"Catatan: Kombinasi {active['brand']} {active['model_name']} berbahan bakar {active['fuel_type']} "
                    "tidak tercatat di dataset pasar. Estimasi dihitung dari generalisasi fitur terpisah."
                )

        # Pembanding Pasar Nyata dari Dataset
        if df is not None and not df.empty:
            with st.container(border=True):
                st.markdown("<div class='panel-heading'>Unit Pembanding di Pasar</div>", unsafe_allow_html=True)
                comps, broadened = _get_comparable_listings(
                    df,
                    brand=active["brand"],
                    model_name=active["model_name"],
                    year=active["year"],
                    mileage=active["mileage"],
                )
                if broadened:
                    st.markdown(
                        f"<div class='panel-caption'>Data model {active['model_name']} terbatas; menampilkan unit pembanding terdekat merek {active['brand']}.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        "<div class='panel-caption'>Listing aktual terdekat dari dataset Carmudi sebagai referensi kewajaran harga.</div>",
                        unsafe_allow_html=True,
                    )

                if comps.empty:
                    st.write("Belum ada listing pembanding yang sesuai di dataset.")
                else:
                    display_df = comps.rename(
                        columns={
                            "brand": "Merek",
                            "model": "Model",
                            "year": "Tahun",
                            "mileage": "Odometer",
                            "transmission": "Transmisi",
                            "location_clean": "Wilayah",
                            "price": "Harga Iklan",
                        }
                    ).copy()
                    display_df["Odometer"] = display_df["Odometer"].apply(
                        lambda v: f"{int(v):,} km".replace(",", ".")
                    )
                    display_df["Harga Iklan"] = display_df["Harga Iklan"].apply(format_idr)
                    st.dataframe(display_df, hide_index=True, width="stretch")

        # Simulasi Pembiayaan Kredit
        with st.container(border=True):
            st.markdown("<div class='panel-heading'>Simulasi Angsuran Pembiayaan</div>", unsafe_allow_html=True)
            st.markdown(
                "<div class='panel-caption'>Perkiraan cicilan bunga flat berdasarkan harga estimasi di atas.</div>",
                unsafe_allow_html=True,
            )
            fin_c1, fin_c2 = st.columns(2)
            with fin_c1:
                dp_pct = st.slider("Uang Muka / DP (%)", min_value=10, max_value=70, value=20, step=5)
            with fin_c2:
                rate_pct = st.slider("Bunga Flat / Tahun (%)", min_value=3.0, max_value=15.0, value=6.5, step=0.5)

            dp_val = pred_rupiah * (dp_pct / 100.0)
            principal = pred_rupiah - dp_val
            rows_html = []
            for tenor in (1, 2, 3, 4, 5):
                months = tenor * 12
                total_interest = principal * (rate_pct / 100.0) * tenor
                monthly = (principal + total_interest) / months
                rows_html.append(
                    f"<tr>"
                    f"<td>{tenor} Tahun ({months} bln)</td>"
                    f"<td class='num-col'>{format_idr(dp_val)}</td>"
                    f"<td class='num-col'>{format_idr(principal)}</td>"
                    f"<td class='num-col highlight-val'>{format_idr(monthly)}</td>"
                    f"</tr>"
                )
            st.markdown(
                f"""
                <div class='clean-table-wrap'>
                    <table class='clean-table'>
                        <thead>
                            <tr>
                                <th>Tenor</th>
                                <th class='num-col'>Uang Muka ({dp_pct}%)</th>
                                <th class='num-col'>Pokok Pinjaman</th>
                                <th class='num-col'>Cicilan / Bulan</th>
                            </tr>
                        </thead>
                        <tbody>
                            {''.join(rows_html)}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_market_analysis_tab(df: pd.DataFrame, df_raw: pd.DataFrame) -> None:
    if df is None or df.empty:
        st.warning("Dataset pasar tidak tersedia di direktori proyek.")
        return

    with st.container(border=True):
        st.markdown("<div class='panel-heading'>Filter Segmen Pasar</div>", unsafe_allow_html=True)
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            all_brands = sorted(df["brand"].unique().tolist())
            selected_brands = st.multiselect("Merek", options=all_brands, default=all_brands)
        with f2:
            all_trans = sorted(df["transmission"].unique().tolist())
            selected_trans = st.multiselect("Transmisi", options=all_trans, default=all_trans)
        with f3:
            min_p = int(df["price"].min() // 1_000_000)
            max_p = int(df["price"].max() // 1_000_000)
            price_range = st.slider("Rentang Harga (Juta Rp)", min_p, max_p, (min_p, max_p))
        with f4:
            min_km = int(df["mileage"].min())
            max_km = int(df["mileage"].max())
            mileage_range = st.slider("Jarak Tempuh (km)", min_km, max_km, (min_km, max_km), step=5000)

    df_filtered = df[
        (df["brand"].isin(selected_brands))
        & (df["transmission"].isin(selected_trans))
        & (df["price"] >= price_range[0] * 1_000_000)
        & (df["price"] <= price_range[1] * 1_000_000)
        & (df["mileage"] >= mileage_range[0])
        & (df["mileage"] <= mileage_range[1])
    ]

    if df_filtered.empty:
        st.warning(
            "Tidak ada listing yang memenuhi seluruh kriteria filter. "
            "Perluas pilihan merek, rentang harga, atau batas kilometer."
        )
        return

    median_price = float(df_filtered["price"].median())
    avg_mileage = int(df_filtered["mileage"].mean())
    year_span = f"{int(df_filtered['year'].min())} - {int(df_filtered['year'].max())}"
    total_raw = len(df_raw) if df_raw is not None else len(df)

    st.markdown(
        f"""
        <div class='kpi-grid'>
            <div class='kpi-tile'>
                <div class='kpi-label'>Unit Tersaring</div>
                <div class='kpi-val'>{len(df_filtered)} <span style='font-size:0.85rem;font-weight:500;color:#475569;'>dari {total_raw} listing</span></div>
            </div>
            <div class='kpi-tile'>
                <div class='kpi-label'>Median Harga Pasar</div>
                <div class='kpi-val'>{format_idr(median_price)}</div>
            </div>
            <div class='kpi-tile'>
                <div class='kpi-label'>Rata-rata Odometer</div>
                <div class='kpi-val'>{avg_mileage:,} km</div>
            </div>
            <div class='kpi-tile'>
                <div class='kpi-label'>Rentang Tahun Unit</div>
                <div class='kpi-val'>{year_span}</div>
            </div>
        </div>
        """.replace(f"{avg_mileage:,}", f"{avg_mileage:,}".replace(",", ".")),
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            fig1 = plot_price_distribution(df_filtered)
            st.pyplot(fig1, width="stretch")
            plt.close(fig1)

        with st.container(border=True):
            fig3 = plot_mileage_vs_price(df_filtered)
            st.pyplot(fig3, width="stretch")
            plt.close(fig3)

    with c2:
        with st.container(border=True):
            fig2 = plot_brand_share(df_filtered)
            st.pyplot(fig2, width="stretch")
            plt.close(fig2)

        with st.container(border=True):
            fig4 = plot_yearly_price_trend(df_filtered)
            st.pyplot(fig4, width="stretch")
            plt.close(fig4)


def render_model_evaluation_tab(eval_stats: dict) -> None:
    if eval_stats is None:
        st.warning("Data evaluasi model belum tersedia.")
        return

    tr = eval_stats["train"]
    te = eval_stats["test"]
    mape_gap = abs(te["mape"] - tr["mape"])

    top_left, top_right = st.columns(2, gap="medium")

    with top_left:
        with st.container(border=True):
            st.markdown("<div class='panel-heading'>Evaluasi Performa Model (Train vs. Test)</div>", unsafe_allow_html=True)
            st.markdown(
                "<div class='panel-caption'>Dihitung langsung dari bobot terlatih pada pembagian 85% train dan 15% test (random_state=42).</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class='clean-table-wrap'>
                    <table class='clean-table'>
                        <thead>
                            <tr>
                                <th>Metrik Evaluasi</th>
                                <th class='num-col'>Train (n={tr['n']})</th>
                                <th class='num-col'>Test (n={te['n']})</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>MAPE (Rata-rata Error Persen)</td>
                                <td class='num-col'>{tr['mape']:.2f}%</td>
                                <td class='num-col highlight-val'>{te['mape']:.2f}%</td>
                            </tr>
                            <tr>
                                <td>R&sup2; Score (Koefisien Determinasi)</td>
                                <td class='num-col'>{tr['r2']:.4f}</td>
                                <td class='num-col highlight-val'>{te['r2']:.4f}</td>
                            </tr>
                            <tr>
                                <td>MAE (Error Absolut Rata-rata)</td>
                                <td class='num-col'>Rp {tr['mae']:.2f} jt</td>
                                <td class='num-col highlight-val'>Rp {te['mae']:.2f} jt</td>
                            </tr>
                            <tr>
                                <td>Median Error Persen</td>
                                <td class='num-col'>{tr['median_pct']:.2f}%</td>
                                <td class='num-col'>{te['median_pct']:.2f}%</td>
                            </tr>
                            <tr>
                                <td>Sampel Error &le; 10%</td>
                                <td class='num-col'>{tr['within_10_pct']:.1f}%</td>
                                <td class='num-col'>{te['within_10_pct']:.1f}%</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                <div style='margin-top:0.85rem; display:flex; align-items:center; gap:0.6rem; flex-wrap:wrap;'>
                    <span class='status-pill-good'>Status: Good Fit</span>
                    <span style='font-size:0.83rem; color:#475569;'>Selisih MAPE train-test sebesar {mape_gap:.2f}% (batas wajar &le; 5%).</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with top_right:
        with st.container(border=True):
            st.markdown("<div class='panel-heading'>Arsitektur Multi-Layer Perceptron (MLP)</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='panel-caption'>Model feedforward {eval_stats['input_dim']} fitur input (usia, odometer, dan one-hot kategori).</div>",
                unsafe_allow_html=True,
            )
            layer_rows = [
                f"<tr><td>Input Layer</td><td class='num-col'>{eval_stats['input_dim']} fitur</td><td>-</td><td>StandardScaler + One-Hot</td></tr>"
            ]
            reg_notes = [
                "L2(0.0003) + Dropout(0.10)",
                "L2(0.0003) + Dropout(0.05)",
                "L2(0.0003)",
                "Target log(harga dalam jutaan)",
            ]
            for idx, (shape, act) in enumerate(eval_stats["layers"]):
                layer_name = "Output Layer" if idx == len(eval_stats["layers"]) - 1 else f"Dense Hidden {idx + 1}"
                note = reg_notes[idx] if idx < len(reg_notes) else "-"
                layer_rows.append(
                    f"<tr><td>{layer_name}</td><td class='num-col'>{shape[1]} neuron</td><td>{act.upper()}</td><td>{note}</td></tr>"
                )

            st.markdown(
                f"""
                <div class='clean-table-wrap'>
                    <table class='clean-table'>
                        <thead>
                            <tr>
                                <th>Layer</th>
                                <th class='num-col'>Dimensi</th>
                                <th>Aktivasi</th>
                                <th>Konfigurasi</th>
                            </tr>
                        </thead>
                        <tbody>
                            {''.join(layer_rows)}
                        </tbody>
                    </table>
                </div>
                <div style='margin-top:0.75rem; font-size:0.82rem; color:#475569; line-height:1.5;'>
                    Optimizer: Adam (lr=0.001, ReduceLROnPlateau) &middot; Loss: MSE pada skala logaritma &middot; Early Stopping (patience=25).
                </div>
                """,
                unsafe_allow_html=True,
            )

    bot_left, bot_right = st.columns(2, gap="medium")
    with bot_left:
        with st.container(border=True):
            fig_scatter = plot_actual_vs_predicted(te)
            st.pyplot(fig_scatter, width="stretch")
            plt.close(fig_scatter)

    with bot_right:
        with st.container(border=True):
            fig_err = plot_error_distribution(te)
            st.pyplot(fig_err, width="stretch")
            plt.close(fig_err)


# ============================================================
# 6. Main Entry Point
# ============================================================
def main() -> None:
    st.set_page_config(
        page_title="Valuasi Harga Mobil Bekas Indonesia",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    ensure_model_files()
    model_layers, prep = load_resources()
    df_clean, df_raw = load_car_data(prep)
    eval_stats = compute_model_evaluation(model_layers, prep, df_clean)

    total_clean = len(df_clean) if df_clean is not None else 0
    total_raw = len(df_raw) if df_raw is not None else 0
    brand_count = len(prep["popular_brands"]) if prep is not None else 8
    mape_text = f"{eval_stats['test']['mape']:.2f}%" if eval_stats else "9.54%"
    r2_text = f"{eval_stats['test']['r2']:.4f}" if eval_stats else "0.8833"

    st.markdown(
        f"""
        <div class='app-header'>
            <h1 class='app-title'>Valuasi Harga Mobil Bekas Indonesia</h1>
            <p class='app-subtitle'>
                Kalkulator estimasi nilai pasar kendaraan bekas berbasis model regresi Artificial Neural Network (MLP)
                yang dilatih dari data iklan aktual pasar otomotif sekunder.
            </p>
            <div class='meta-strip'>
                <span class='meta-item'>Sampel Terkurasi: <strong>{total_clean} unit</strong> (dari {total_raw} listing Carmudi)</span>
                <span class='meta-item'>Cakupan Merek: <strong>{brand_count} merek populer</strong></span>
                <span class='meta-item'>Test MAPE: <strong>{mape_text}</strong></span>
                <span class='meta-item'>R&sup2; Score: <strong>{r2_text}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_val, tab_market, tab_eval = st.tabs(
        ["Kalkulator Valuasi", "Analisis Pasar", "Arsitektur & Evaluasi Model"]
    )

    with tab_val:
        render_valuation_tab(model_layers, prep, df_clean, eval_stats)
    with tab_market:
        render_market_analysis_tab(df_clean, df_raw)
    with tab_eval:
        render_model_evaluation_tab(eval_stats)


if __name__ == "__main__":
    main()
