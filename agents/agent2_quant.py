"""
FinSight Agent 2 — Quantitative Analysis
=========================================
Performs technical analysis, forecasting, anomaly detection, and risk scoring
on stock price data.

Inputs:
    - Ticker symbol (str)
    - Price DataFrame from Agent 1 (optional — re-fetches if missing)

Outputs:
    - Dict containing: technical_indicators, forecast, anomalies, risk_score
    - Stored to ChromaDB analysis_results collection

ChromaDB Collections Written:
    - analysis_results (quant analysis data)
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import IsolationForest

from config import settings
from storage.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


class QuantAnalysisAgent:
    """Agent for quantitative technical analysis, forecasting, and risk scoring."""

    def __init__(self, store: Optional[ChromaStore] = None) -> None:
        """
        Initialize the quantitative analysis agent.

        Args:
            store: Optional ChromaStore instance. Creates new one if not provided.
        """
        self.store = store or ChromaStore()
        logger.info("QuantAnalysisAgent initialized")

    def run(self, ticker: str, price_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
        """
        Run the full quantitative analysis pipeline for a ticker.

        Args:
            ticker: Stock ticker symbol.
            price_df: Optional price DataFrame from Agent 1.
                      Re-fetches from yfinance if not provided.

        Returns:
            Dict with keys: ticker, technical_indicators, forecast,
            anomalies, risk_score, risk_label, errors, status.
        """
        logger.info("=== Running quant analysis for %s ===", ticker)
        result: dict[str, Any] = {
            "ticker": ticker,
            "technical_indicators": {},
            "forecast": {},
            "anomalies": {},
            "risk_score": 50,
            "risk_label": "Medium",
            "errors": [],
            "status": "running",
        }

        # Get price data
        if price_df is None or price_df.empty:
            try:
                logger.info("Re-fetching price data for %s", ticker)
                stock = yf.Ticker(ticker)
                end_date = datetime.now()
                start_date = end_date - timedelta(days=settings.STOCK_HISTORY_DAYS)
                price_df = stock.history(
                    start=start_date.strftime("%Y-%m-%d"),
                    end=end_date.strftime("%Y-%m-%d"),
                )
                if price_df.empty:
                    raise ValueError(f"No price data for {ticker}")
            except Exception as e:
                error_msg = f"Failed to get price data for {ticker}: {e}"
                logger.error(error_msg)
                result["errors"].append(error_msg)
                result["status"] = "failed"
                return result

        # Technical indicators
        try:
            indicators = self._compute_technical_indicators(price_df)
            result["technical_indicators"] = indicators
            logger.info("✓ Technical indicators computed for %s", ticker)
        except Exception as e:
            error_msg = f"Technical indicators failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        # Prophet forecast
        try:
            forecast = self._run_prophet_forecast(price_df)
            result["forecast"] = forecast
            logger.info("✓ Prophet forecast complete for %s", ticker)
        except Exception as e:
            error_msg = f"Prophet forecast failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        # Anomaly detection
        try:
            anomalies = self._detect_anomalies(price_df)
            result["anomalies"] = anomalies
            logger.info("✓ Anomaly detection complete for %s", ticker)
        except Exception as e:
            error_msg = f"Anomaly detection failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        # Risk score
        try:
            score, label = self._generate_risk_score(
                result["technical_indicators"],
                result["anomalies"],
                result["forecast"],
            )
            result["risk_score"] = score
            result["risk_label"] = label
            logger.info("✓ Risk score for %s: %d (%s)", ticker, score, label)
        except Exception as e:
            error_msg = f"Risk scoring failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        # Store to ChromaDB
        try:
            analysis_text = (
                f"Quantitative analysis for {ticker}: "
                f"RSI={result['technical_indicators'].get('rsi', 'N/A'):.1f}, "
                f"MACD signal={'bullish' if result['technical_indicators'].get('macd_signal', '') == 'bullish' else 'bearish'}, "
                f"Risk score={result['risk_score']} ({result['risk_label']}), "
                f"Anomalies detected={result['anomalies'].get('anomaly_count', 0)}"
            )
            metadata = {
                "rsi": str(result["technical_indicators"].get("rsi", "")),
                "macd_histogram": str(result["technical_indicators"].get("macd_histogram", "")),
                "risk_score": str(result["risk_score"]),
                "risk_label": result["risk_label"],
                "anomaly_count": str(result["anomalies"].get("anomaly_count", 0)),
                "forecast_trend": result["forecast"].get("trend", "unknown"),
            }
            self.store.store_analysis(ticker, "quant", analysis_text, metadata)
        except Exception as e:
            logger.warning("Failed to store quant analysis for %s: %s", ticker, e)

        result["status"] = "complete"
        return result

    def _compute_technical_indicators(self, df: pd.DataFrame) -> dict[str, Any]:
        """
        Compute technical indicators from price data.

        Indicators computed:
            - RSI (14-period)
            - MACD (12/26/9)
            - Bollinger Bands (20-period, 2 std)
            - 20-day and 50-day moving averages
            - Volume anomaly flag

        Args:
            df: Price DataFrame with OHLCV columns.

        Returns:
            Dict of all computed indicators.
        """
        close = df["Close"].copy()
        volume = df["Volume"].copy()

        # RSI (14-period)
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.rolling(window=14, min_periods=1).mean()
        avg_loss = loss.rolling(window=14, min_periods=1).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        current_rsi = float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0

        # MACD (12/26/9)
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        macd_histogram = float(macd_line.iloc[-1] - signal_line.iloc[-1])
        macd_signal = "bullish" if macd_histogram > 0 else "bearish"

        # Bollinger Bands (20-period, 2 std)
        sma_20 = close.rolling(window=20).mean()
        std_20 = close.rolling(window=20).std()
        upper_band = float(sma_20.iloc[-1] + 2 * std_20.iloc[-1]) if not pd.isna(sma_20.iloc[-1]) else 0
        lower_band = float(sma_20.iloc[-1] - 2 * std_20.iloc[-1]) if not pd.isna(sma_20.iloc[-1]) else 0
        current_price = float(close.iloc[-1])
        bb_position = "above" if current_price > upper_band else ("below" if current_price < lower_band else "within")

        # Moving averages
        ma_20 = float(sma_20.iloc[-1]) if not pd.isna(sma_20.iloc[-1]) else current_price
        ma_50 = float(close.rolling(window=50).mean().iloc[-1]) if len(close) >= 50 else ma_20

        # Volume anomaly
        avg_vol = float(volume.mean())
        current_vol = float(volume.iloc[-1])
        volume_anomaly = current_vol > (2 * avg_vol)

        return {
            "rsi": round(current_rsi, 2),
            "rsi_signal": "overbought" if current_rsi > 70 else ("oversold" if current_rsi < 30 else "neutral"),
            "macd_line": round(float(macd_line.iloc[-1]), 4),
            "macd_signal_line": round(float(signal_line.iloc[-1]), 4),
            "macd_histogram": round(macd_histogram, 4),
            "macd_signal": macd_signal,
            "bollinger_upper": round(upper_band, 2),
            "bollinger_lower": round(lower_band, 2),
            "bollinger_position": bb_position,
            "ma_20": round(ma_20, 2),
            "ma_50": round(ma_50, 2),
            "current_price": round(current_price, 2),
            "volume_anomaly": volume_anomaly,
            "avg_volume": int(avg_vol),
            "current_volume": int(current_vol),
        }

    def _run_prophet_forecast(self, df: pd.DataFrame) -> dict[str, Any]:
        """
        Run Facebook Prophet forecast on closing prices.

        Forecasts 30 days ahead and computes MAPE on the last 14 days
        as an accuracy metric.

        Args:
            df: Price DataFrame with DatetimeIndex and 'Close' column.

        Returns:
            Dict with: forecast_values (list), trend, mape, forecast_end_date.
        """
        try:
            from prophet import Prophet
        except ImportError:
            logger.warning("Prophet not installed — skipping forecast")
            return {
                "trend": "unknown",
                "mape": None,
                "forecast_values": [],
                "error": "Prophet not installed. Install with: pip install prophet",
            }

        # Prepare data for Prophet (requires 'ds' and 'y' columns)
        prophet_df = df.reset_index()[["Date" if "Date" in df.reset_index().columns else df.index.name or "index", "Close"]].copy()
        prophet_df.columns = ["ds", "y"]
        prophet_df["ds"] = pd.to_datetime(prophet_df["ds"]).dt.tz_localize(None)

        # Fit model (suppress Prophet stdout)
        model = Prophet(
            daily_seasonality=False,
            weekly_seasonality=True,
            yearly_seasonality=False,
            changepoint_prior_scale=0.05,
        )
        model.fit(prophet_df)

        # Forecast 30 days
        future = model.make_future_dataframe(periods=30)
        forecast = model.predict(future)

        # Extract forecast values for the next 30 days
        forecast_future = forecast.tail(30)
        forecast_values = [
            {
                "date": row["ds"].strftime("%Y-%m-%d"),
                "yhat": round(row["yhat"], 2),
                "yhat_lower": round(row["yhat_lower"], 2),
                "yhat_upper": round(row["yhat_upper"], 2),
            }
            for _, row in forecast_future.iterrows()
        ]

        # Compute MAPE on last 14 actual days
        actual_last14 = prophet_df.tail(14)
        predicted_last14 = forecast[forecast["ds"].isin(actual_last14["ds"])]
        if len(predicted_last14) > 0 and len(actual_last14) > 0:
            merged = actual_last14.merge(predicted_last14[["ds", "yhat"]], on="ds")
            mape = float(np.mean(np.abs((merged["y"] - merged["yhat"]) / merged["y"])) * 100)
        else:
            mape = None

        # Determine trend
        first_forecast = forecast_future["yhat"].iloc[0]
        last_forecast = forecast_future["yhat"].iloc[-1]
        trend = "bullish" if last_forecast > first_forecast * 1.02 else (
            "bearish" if last_forecast < first_forecast * 0.98 else "sideways"
        )

        return {
            "forecast_values": forecast_values,
            "trend": trend,
            "mape": round(mape, 2) if mape is not None else None,
            "forecast_start": forecast_values[0]["date"] if forecast_values else None,
            "forecast_end": forecast_values[-1]["date"] if forecast_values else None,
        }

    def _detect_anomalies(self, df: pd.DataFrame) -> dict[str, Any]:
        """
        Detect anomalous trading days using Isolation Forest.

        Features used: Close price and Volume.

        Args:
            df: Price DataFrame with 'Close' and 'Volume' columns.

        Returns:
            Dict with: anomaly_count, anomaly_dates, total_days.
        """
        features = df[["Close", "Volume"]].copy().dropna()

        if len(features) < 10:
            return {"anomaly_count": 0, "anomaly_dates": [], "total_days": len(features)}

        # Normalize features
        features_norm = (features - features.mean()) / features.std()

        model = IsolationForest(contamination=0.1, random_state=42, n_estimators=100)
        predictions = model.fit_predict(features_norm)

        anomaly_mask = predictions == -1
        anomaly_dates = [
            d.strftime("%Y-%m-%d") for d in features.index[anomaly_mask]
        ]

        return {
            "anomaly_count": int(anomaly_mask.sum()),
            "anomaly_dates": anomaly_dates,
            "total_days": len(features),
        }

    def _generate_risk_score(
        self,
        indicators: dict[str, Any],
        anomalies: dict[str, Any],
        forecast: dict[str, Any],
    ) -> tuple[int, str]:
        """
        Generate a weighted risk score from 0-100.

        Scoring weights:
            - RSI overbought/oversold: ±20 pts
            - MACD signal cross: ±15 pts
            - Price vs Bollinger: ±15 pts
            - Anomaly count: up to -20 pts
            - Forecast trend: ±30 pts

        Args:
            indicators: Technical indicators dict.
            anomalies: Anomaly detection results.
            forecast: Prophet forecast results.

        Returns:
            Tuple of (score: int 0-100, label: str).
            Higher score = higher risk.
        """
        score = 50  # Start at neutral

        # RSI component (±20)
        rsi = indicators.get("rsi", 50)
        if rsi > 70:
            score += 20  # Overbought = higher risk
        elif rsi < 30:
            score -= 20  # Oversold = lower risk (potential upside)
        elif rsi > 60:
            score += 10
        elif rsi < 40:
            score -= 10

        # MACD component (±15)
        macd_sig = indicators.get("macd_signal", "neutral")
        if macd_sig == "bearish":
            score += 15
        elif macd_sig == "bullish":
            score -= 15

        # Bollinger component (±15)
        bb_pos = indicators.get("bollinger_position", "within")
        if bb_pos == "above":
            score += 15  # Above upper band = potentially overextended
        elif bb_pos == "below":
            score -= 15  # Below lower band = potential value

        # Anomaly component (up to +20)
        anomaly_count = anomalies.get("anomaly_count", 0)
        if anomaly_count >= 5:
            score += 20
        elif anomaly_count >= 3:
            score += 10
        elif anomaly_count >= 1:
            score += 5

        # Forecast component (±30)
        trend = forecast.get("trend", "sideways")
        if trend == "bearish":
            score += 30
        elif trend == "bullish":
            score -= 30

        # Clamp to 0-100
        score = max(0, min(100, score))

        # Label
        if score >= 70:
            label = "High"
        elif score >= 40:
            label = "Medium"
        else:
            label = "Low"

        return score, label
