"""
FinSight Streamlit Dashboard
=============================
Interactive dashboard for visualizing FinSight analysis results.

Features:
    - Ticker selector from ChromaDB stored tickers
    - Metric cards: Price, Day Change, Risk Score, Sentiment
    - 90-day price chart
    - Sentiment breakdown bar chart
    - Technical indicators table
    - Claude analysis text
    - PDF report download
    - Auto-refresh toggle
    - "Run Pipeline Now" button

Usage:
    streamlit run dashboard/app.py
"""

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings


# --- Page Config ---
st.set_page_config(
    page_title="FinSight Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(15,52,96,0.6) 0%, rgba(26,26,46,0.8) 100%);
        border: 1px solid rgba(99, 179, 237, 0.2);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }

    div[data-testid="stMetric"] label {
        color: rgba(255, 255, 255, 0.7) !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #63b3ed !important;
        font-weight: 700;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0a0a1a 100%);
        border-right: 1px solid rgba(99, 179, 237, 0.15);
    }

    /* Headers */
    h1, h2, h3 {
        color: #e2e8f0 !important;
    }

    /* Expander */
    details {
        background: rgba(15, 52, 96, 0.3) !important;
        border: 1px solid rgba(99, 179, 237, 0.15) !important;
        border-radius: 8px !important;
    }

    /* Tables */
    .stDataFrame {
        border: 1px solid rgba(99, 179, 237, 0.2);
        border-radius: 8px;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #0f3460 0%, #1a1a6e 100%) !important;
        color: white !important;
        border: 1px solid rgba(99, 179, 237, 0.3) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        border-color: #63b3ed !important;
        box-shadow: 0 0 15px rgba(99, 179, 237, 0.3) !important;
    }

    /* Charts */
    .stPlotlyChart, .stVegaLiteChart {
        background: rgba(15, 52, 96, 0.2);
        border-radius: 12px;
        padding: 8px;
    }
</style>
""", unsafe_allow_html=True)


def get_chroma_store():
    """Get or create ChromaStore instance."""
    try:
        from storage.chroma_store import ChromaStore
        return ChromaStore()
    except Exception as e:
        st.error(f"Failed to connect to ChromaDB: {e}")
        return None


def get_stored_tickers(store) -> list[str]:
    """Get list of tickers with stored data."""
    if store is None:
        return settings.WATCH_LIST
    try:
        tickers = store.get_stored_tickers()
        return tickers if tickers else settings.WATCH_LIST
    except Exception:
        return settings.WATCH_LIST


def parse_analysis_metadata(metadatas: list) -> dict:
    """Parse ChromaDB metadata into structured dict."""
    result = {}
    for meta in metadatas:
        if meta and "analysis_type" in meta:
            result[meta["analysis_type"]] = meta
    return result


def main() -> None:
    """Main dashboard layout and logic."""

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("## 📊 FinSight")
        st.markdown("*Multi-Agent Financial Intelligence*")
        st.markdown("---")

        store = get_chroma_store()
        tickers = get_stored_tickers(store)

        selected_ticker = st.selectbox(
            "Select Ticker",
            options=tickers,
            index=0,
            help="Choose a ticker to view analysis results",
        )

        st.markdown("---")

        # Auto-refresh toggle
        auto_refresh = st.toggle("🔄 Auto-Refresh (60s)", value=False)

        # Run Pipeline button
        st.markdown("---")
        st.markdown("### ⚡ Actions")

        if st.button("🚀 Run Pipeline Now", use_container_width=True):
            with st.spinner(f"Starting pipeline for {selected_ticker}..."):
                try:
                    resp = requests.post(
                        f"http://localhost:{settings.API_PORT}/run/{selected_ticker}",
                        timeout=10,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"Pipeline queued! Job ID: {data.get('job_id', 'N/A')}")
                    else:
                        st.warning("API not available — start the API server first")
                except requests.exceptions.ConnectionError:
                    st.warning(
                        "⚠️ API server not running. Start it with:\n"
                        "`uvicorn api.server:app --reload --port 8000`"
                    )
                except Exception as e:
                    st.error(f"Error: {e}")

        # Info
        st.markdown("---")
        st.markdown(f"**Version:** {settings.API_VERSION}")
        st.markdown(f"**Model:** {settings.GROQ_MODEL}")
        st.markdown(f"**Watchlist:** {', '.join(settings.WATCH_LIST)}")

    # --- Main Content ---
    st.title(f"📈 {selected_ticker} Analysis")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if store is None:
        st.error("Cannot connect to ChromaDB. Please check your configuration.")
        return

    # Fetch all data for selected ticker
    try:
        all_data = store.get_all_for_ticker(selected_ticker)
    except Exception as e:
        st.error(f"Failed to fetch data: {e}")
        all_data = {"news": {"documents": [], "metadatas": []},
                     "price_summaries": {"documents": [], "metadatas": []},
                     "analyses": {"documents": [], "metadatas": []}}

    # Parse metadata
    price_meta = {}
    if all_data["price_summaries"]["metadatas"]:
        price_meta = all_data["price_summaries"]["metadatas"][-1] if all_data["price_summaries"]["metadatas"] else {}

    analysis_meta = parse_analysis_metadata(all_data["analyses"].get("metadatas", []))
    quant_meta = analysis_meta.get("quant", {})
    sentiment_meta = analysis_meta.get("sentiment", {})

    # === Row 1: Metric Cards ===
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        latest_price = price_meta.get("latest_close", "N/A")
        try:
            latest_price = f"${float(latest_price):,.2f}"
        except (ValueError, TypeError):
            latest_price = "N/A"
        st.metric("💰 Latest Price", latest_price)

    with col2:
        day_change = price_meta.get("day_change_pct", "N/A")
        try:
            day_change_f = float(day_change)
            st.metric("📉 Day Change", f"{day_change_f:+.2f}%",
                       delta=f"{day_change_f:+.2f}%")
        except (ValueError, TypeError):
            st.metric("📉 Day Change", "N/A")

    with col3:
        risk_score = quant_meta.get("risk_score", "N/A")
        risk_label = quant_meta.get("risk_label", "N/A")
        st.metric("⚠️ Risk Score", f"{risk_score}/100", delta=risk_label)

    with col4:
        sentiment_label = sentiment_meta.get("sentiment_label", "N/A")
        emoji = "🟢" if sentiment_label == "Bullish" else "🔴" if sentiment_label == "Bearish" else "🟡"
        st.metric("💬 Sentiment", f"{emoji} {sentiment_label}")

    st.markdown("---")

    # === Row 2: Price Chart ===
    st.subheader("📊 90-Day Price History")

    try:
        import yfinance as yf
        stock = yf.Ticker(selected_ticker)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=settings.STOCK_HISTORY_DAYS)
        hist = stock.history(start=start_date.strftime("%Y-%m-%d"), end=end_date.strftime("%Y-%m-%d"))

        if not hist.empty:
            chart_data = hist[["Close"]].copy()
            chart_data.columns = ["Close Price ($)"]
            st.line_chart(chart_data, use_container_width=True)
        else:
            st.info("No price history available")
    except Exception as e:
        st.warning(f"Could not load price chart: {e}")

    st.markdown("---")

    # === Row 3: Two columns — Sentiment + Technical ===
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("💬 Sentiment Breakdown")

        avg_pos = sentiment_meta.get("avg_positive", "0")
        avg_neg = sentiment_meta.get("avg_negative", "0")
        avg_neu = sentiment_meta.get("avg_neutral", "0")

        try:
            sentiment_df = pd.DataFrame({
                "Category": ["Positive", "Negative", "Neutral"],
                "Score": [float(avg_pos), float(avg_neg), float(avg_neu)],
            })
            st.bar_chart(sentiment_df.set_index("Category"), use_container_width=True)
        except (ValueError, TypeError):
            st.info("No sentiment data available. Run the pipeline first.")

    with right_col:
        st.subheader("📐 Technical Indicators")

        if quant_meta:
            indicators_df = pd.DataFrame([
                {"Indicator": "RSI (14)", "Value": quant_meta.get("rsi", "N/A")},
                {"Indicator": "MACD Histogram", "Value": quant_meta.get("macd_histogram", "N/A")},
                {"Indicator": "Risk Score", "Value": f"{quant_meta.get('risk_score', 'N/A')}/100"},
                {"Indicator": "Risk Level", "Value": quant_meta.get("risk_label", "N/A")},
                {"Indicator": "Anomalies", "Value": quant_meta.get("anomaly_count", "N/A")},
                {"Indicator": "Forecast Trend", "Value": quant_meta.get("forecast_trend", "N/A")},
            ])
            st.dataframe(indicators_df, use_container_width=True, hide_index=True)
        else:
            st.info("No technical analysis data available. Run the pipeline first.")

    st.markdown("---")

    # === Row 4: Claude Analysis ===
    st.subheader("🤖 AI Analysis")

    report_docs = [
        doc for doc, meta in zip(
            all_data["analyses"].get("documents", []),
            all_data["analyses"].get("metadatas", [])
        )
        if meta and meta.get("analysis_type") == "report"
    ]

    if report_docs:
        with st.expander("View Full Analysis", expanded=True):
            st.markdown(report_docs[-1])
    else:
        st.info("No AI analysis available yet. Run the full pipeline to generate a report.")

    st.markdown("---")

    # === Row 5: PDF Download ===
    st.subheader("📄 Download Report")

    output_dir = settings.OUTPUT_DIR
    reports = sorted(
        output_dir.glob(f"{selected_ticker}_*.pdf"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if reports:
        latest = reports[0]
        with open(latest, "rb") as f:
            st.download_button(
                label=f"📥 Download {latest.name}",
                data=f,
                file_name=latest.name,
                mime="application/pdf",
                use_container_width=True,
            )
        st.caption(f"Generated: {datetime.fromtimestamp(latest.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}")
    else:
        st.info(f"No PDF reports found for {selected_ticker}. Run the full pipeline first.")

    # === News Feed ===
    with st.expander("📰 Latest News"):
        news_docs = all_data["news"].get("documents", [])
        news_meta = all_data["news"].get("metadatas", [])

        if news_docs:
            for doc, meta in zip(news_docs[:10], news_meta[:10]):
                source = meta.get("source", "Unknown") if meta else "Unknown"
                st.markdown(f"**[{source}]** {doc[:200]}")
                st.markdown("---")
        else:
            st.info("No news articles stored yet. Run the pipeline to harvest news.")

    # Auto-refresh
    if auto_refresh:
        time.sleep(60)
        st.rerun()


if __name__ == "__main__":
    main()
