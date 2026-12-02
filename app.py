import os
import json

import anthropic
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

st.set_page_config(page_title="Pemantau Saham IDX", layout="wide")

RANGES = {
    "1 hari (5 menit)": ("1d", "5m"),
    "5 hari (15 menit)": ("5d", "15m"),
    "6 bulan (harian)": ("6mo", "1d"),
    "1 tahun (harian)": ("1y", "1d"),
}


# ---------- Data ----------
@st.cache_data(ttl=30)
def get_history(code: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.Ticker(f"{code}.JK").history(period=period, interval=interval)
    return df.dropna(subset=["Close"]) if not df.empty else df


@st.cache_data(ttl=3600)
def get_fundamentals(code: str) -> dict:
    try:
        info = yf.Ticker(f"{code}.JK").info
    except Exception:
        return {}
    keys = [
        "longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE",
        "priceToBook", "returnOnEquity", "profitMargins", "debtToEquity",
        "dividendYield", "revenueGrowth", "earningsGrowth", "targetMeanPrice",
        "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
    ]
    return {k: info.get(k) for k in keys if info.get(k) is not None}


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    df["SMA20"] = c.rolling(20).mean()
    df["SMA50"] = c.rolling(50).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI"] = 100 - 100 / (1 + gain / loss)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    std = c.rolling(20).std()
    df["BBU"] = df["SMA20"] + 2 * std
    df["BBL"] = df["SMA20"] - 2 * std
    return df


def make_chart(df: pd.DataFrame, daily: bool) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
    )
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"],
        close=df["Close"], name="Harga"), row=1, col=1)
    for col, color in [("SMA20", "orange"), ("SMA50", "royalblue"),
                       ("BBU", "gray"), ("BBL", "gray")]:
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col,
                                 line=dict(width=1, color=color)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                             line=dict(color="purple")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["Signal"], name="Signal"), row=3, col=1)
    if daily:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(height=520, xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
    return fig


# ---------- Analisis AI ----------
def build_payload(code: str) -> dict:
    daily = add_indicators(get_history(code, "1y", "1d"))
    last = daily.iloc[-1]
    ret = lambda n: round((daily["Close"].iloc[-1] / daily["Close"].iloc[-n] - 1) * 100, 2) if len(daily) > n else None
    tech = {
        "harga_terakhir": round(float(last["Close"]), 2),
        "SMA20": round(float(last["SMA20"]), 2),
        "SMA50": round(float(last["SMA50"]), 2),
        "RSI14": round(float(last["RSI"]), 1),
        "MACD": round(float(last["MACD"]), 3),
        "MACD_signal": round(float(last["Signal"]), 3),
        "Bollinger_atas": round(float(last["BBU"]), 2),
        "Bollinger_bawah": round(float(last["BBL"]), 2),
        "tertinggi_1th": round(float(daily["High"].max()), 2),
        "terendah_1th": round(float(daily["Low"].min()), 2),
        "return_1bln_persen": ret(21),
        "return_3bln_persen": ret(63),
        "volume_terakhir": int(last["Volume"]),
        "volume_rata2_20hari": int(daily["Volume"].tail(20).mean()),
    }
    return {"kode": code, "teknikal": tech, "fundamental": get_fundamentals(code)}


SYSTEM = (
    "Kamu analis saham Indonesia (IDX). Jawab dalam Bahasa Indonesia, ringkas dan terstruktur "
    "dengan bagian: 1) Analisis Teknikal (tren, momentum, support/resistance), "
    "2) Analisis Fundamental (valuasi, profitabilitas, risiko utang), "
    "3) Prospek ke Depan (skenario bullish/netral/bearish dengan level harga acuan), "
    "4) Risiko utama. Gunakan HANYA data yang diberikan; jika data fundamental kosong, katakan "
    "tidak tersedia dan jangan mengarang angka. Jangan beri kepastian prediksi. "
    "Akhiri dengan satu kalimat bahwa ini bukan nasihat investasi."
)


def run_ai(code: str, api_key: str) -> str:
    client = anthropic.Anthropic(api_key=api_key)
    payload = build_payload(code)
    msg = client.messages.create(
        model=MODEL, max_tokens=1500, system=SYSTEM,
        messages=[{"role": "user",
                   "content": "Analisis saham ini:\n" + json.dumps(payload, ensure_ascii=False)}],
    )
    return msg.content[0].text


# ---------- UI ----------
st.title("📈 Pemantau Saham IDX + Analisis AI")

with st.sidebar:
    raw = st.text_input("Watchlist (kode, pisah koma)", "BBCA,BBRI,BMRI,TLKM,ASII")
    codes = [c.strip().upper().replace(".JK", "") for c in raw.split(",") if c.strip()]
    selected = st.selectbox("Saham dipilih", codes)
    rng = st.selectbox("Rentang grafik", list(RANGES))
    refresh = st.slider("Refresh otomatis (detik)", 15, 120, 30, step=15)
    api_key = st.text_input("Anthropic API key", value=os.getenv("ANTHROPIC_API_KEY", ""),
                            type="password")
    st.caption("Data Yahoo Finance, umumnya tertunda ±10-15 menit.")


@st.fragment(run_every=refresh)
def live_section():
    rows = []
    for code in codes:
        h = get_history(code, "5d", "1d")
        if len(h) >= 2:
            last, prev = h["Close"].iloc[-1], h["Close"].iloc[-2]
            rows.append({"Kode": code, "Harga": round(last, 2),
                         "Perubahan %": round((last / prev - 1) * 100, 2),
                         "Volume": int(h["Volume"].iloc[-1])})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    period, interval = RANGES[rng]
    df = get_history(selected, period, interval)
    if df.empty:
        st.warning("Data tidak tersedia untuk saham/rentang ini.")
        return
    st.plotly_chart(make_chart(add_indicators(df), interval == "1d"),
                    use_container_width=True)
    st.caption(f"Terakhir diperbarui: {pd.Timestamp.now():%H:%M:%S}")


live_section()

st.subheader(f"🤖 Analisis AI: {selected}")
if st.button("Analisis sekarang"):
    if not api_key:
        st.error("Isi Anthropic API key di sidebar.")
    else:
        with st.spinner("Menganalisis..."):
            try:
                st.markdown(run_ai(selected, api_key))
            except Exception as e:
                st.error(f"Gagal: {e}")
st.caption("Hanya alat bantu analisis, bukan nasihat investasi. Prediksi AI bisa salah.")
