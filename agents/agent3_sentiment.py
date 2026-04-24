"""
FinSight Agent 3 — Sentiment Analysis
======================================
Performs NLP sentiment analysis on financial news using FinBERT.

Inputs:
    - Ticker symbol (str)
    - News articles list (optional — queries ChromaDB if not provided)

Outputs:
    - Dict containing: article_scores, aggregate_sentiment, sentiment_label,
      sentiment_momentum, sudden_shift flag, correlation_signal

ChromaDB Collections Read:
    - financial_news (if articles not provided directly)
ChromaDB Collections Written:
    - analysis_results (sentiment analysis data)
"""

import functools
import logging
from typing import Any, Optional

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import settings
from storage.chroma_store import ChromaStore

logger = logging.getLogger(__name__)

# Module-level cache for FinBERT model and tokenizer
_finbert_model = None
_finbert_tokenizer = None


def _load_finbert() -> tuple:
    """
    Load FinBERT model and tokenizer. Cached after first call.

    Returns:
        Tuple of (tokenizer, model).
    """
    global _finbert_model, _finbert_tokenizer

    if _finbert_model is not None and _finbert_tokenizer is not None:
        return _finbert_tokenizer, _finbert_model

    logger.info("Loading FinBERT model (%s)... This may take a moment on first run.", settings.FINBERT_MODEL)

    try:
        _finbert_tokenizer = AutoTokenizer.from_pretrained(settings.FINBERT_MODEL)
        _finbert_model = AutoModelForSequenceClassification.from_pretrained(settings.FINBERT_MODEL)
        _finbert_model.eval()  # Set to evaluation mode
        logger.info("✓ FinBERT model loaded successfully")
        return _finbert_tokenizer, _finbert_model
    except Exception as e:
        logger.error("Failed to load FinBERT: %s", e)
        raise


class SentimentAgent:
    """Agent for performing FinBERT-based sentiment analysis on financial news."""

    def __init__(self, store: Optional[ChromaStore] = None) -> None:
        """
        Initialize the sentiment analysis agent.

        Args:
            store: Optional ChromaStore instance. Creates new one if not provided.
        """
        self.store = store or ChromaStore()
        logger.info("SentimentAgent initialized")

    def run(
        self,
        ticker: str,
        news_articles: Optional[list[dict[str, Any]]] = None,
        price_data: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Run sentiment analysis on news articles for a ticker.

        Args:
            ticker: Stock ticker symbol.
            news_articles: Optional list of article dicts.
                           Queries ChromaDB if not provided.
            price_data: Optional price data dict for correlation analysis.

        Returns:
            Dict with keys: ticker, article_scores, aggregate, sentiment_label,
            sentiment_momentum, sudden_shift, correlation_signal, errors, status.
        """
        logger.info("=== Running sentiment analysis for %s ===", ticker)
        result: dict[str, Any] = {
            "ticker": ticker,
            "article_scores": [],
            "aggregate": {},
            "sentiment_label": "Neutral",
            "sentiment_momentum": 0.0,
            "sudden_shift": False,
            "correlation_signal": "No data available",
            "errors": [],
            "status": "running",
        }

        # Get news articles if not provided
        if not news_articles:
            try:
                stored = self.store.query_news(
                    query=f"{ticker} stock market news",
                    ticker=ticker,
                    n_results=settings.MAX_NEWS_ARTICLES,
                )
                documents = stored.get("documents", [[]])[0]
                if documents:
                    news_articles = [{"title": doc, "summary": doc} for doc in documents]
                    logger.info("Retrieved %d articles from ChromaDB for %s", len(news_articles), ticker)
                else:
                    logger.warning("No news articles found in ChromaDB for %s", ticker)
                    result["errors"].append(f"No news articles available for {ticker}")
                    result["status"] = "no_data"
                    return result
            except Exception as e:
                error_msg = f"Failed to retrieve news from ChromaDB for {ticker}: {e}"
                logger.error(error_msg)
                result["errors"].append(error_msg)
                result["status"] = "failed"
                return result

        if not news_articles:
            result["status"] = "no_data"
            return result

        # Score each article
        try:
            for article in news_articles:
                text = f"{article.get('title', '')}. {article.get('summary', '')}"
                score = self._score_article(text)
                score["title"] = article.get("title", "")[:100]
                result["article_scores"].append(score)
            logger.info("✓ Scored %d articles for %s", len(result["article_scores"]), ticker)
        except Exception as e:
            error_msg = f"Article scoring failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)
            result["status"] = "partial"

        # Aggregate scores
        if result["article_scores"]:
            try:
                aggregate = self._aggregate_scores(result["article_scores"])
                result["aggregate"] = aggregate
                result["sentiment_label"] = aggregate.get("label", "Neutral")
                result["sentiment_momentum"] = aggregate.get("sentiment_momentum", 0.0)
                result["sudden_shift"] = aggregate.get("sudden_shift", False)
                logger.info("✓ Sentiment for %s: %s (momentum: %.3f)",
                            ticker, result["sentiment_label"], result["sentiment_momentum"])
            except Exception as e:
                error_msg = f"Score aggregation failed for {ticker}: {e}"
                logger.error(error_msg)
                result["errors"].append(error_msg)

        # Correlate with price
        if price_data:
            try:
                result["correlation_signal"] = self._correlate_with_price(
                    result["article_scores"], price_data
                )
            except Exception as e:
                logger.warning("Price-sentiment correlation failed for %s: %s", ticker, e)

        # Store to ChromaDB
        try:
            analysis_text = (
                f"Sentiment analysis for {ticker}: {result['sentiment_label']} "
                f"(momentum: {result['sentiment_momentum']:.3f}). "
                f"Analyzed {len(result['article_scores'])} articles. "
                f"Sudden shift: {result['sudden_shift']}. "
                f"Signal: {result['correlation_signal']}"
            )
            metadata = {
                "sentiment_label": result["sentiment_label"],
                "sentiment_momentum": str(result["sentiment_momentum"]),
                "sudden_shift": str(result["sudden_shift"]),
                "articles_analyzed": str(len(result["article_scores"])),
                "avg_positive": str(result["aggregate"].get("avg_positive", 0)),
                "avg_negative": str(result["aggregate"].get("avg_negative", 0)),
                "avg_neutral": str(result["aggregate"].get("avg_neutral", 0)),
            }
            self.store.store_analysis(ticker, "sentiment", analysis_text, metadata)
        except Exception as e:
            logger.warning("Failed to store sentiment analysis for %s: %s", ticker, e)

        result["status"] = "complete"
        return result

    def _score_article(self, text: str) -> dict[str, Any]:
        """
        Run FinBERT inference on a single article text.

        Args:
            text: Article text (title + summary). Truncated to 512 tokens.

        Returns:
            Dict with keys: positive, negative, neutral, label.
        """
        tokenizer, model = _load_finbert()

        # Tokenize with truncation to 512 tokens
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )

        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)

        probs = probabilities[0].tolist()

        # FinBERT output order: positive, negative, neutral
        scores = {
            "positive": round(probs[0], 4),
            "negative": round(probs[1], 4),
            "neutral": round(probs[2], 4),
        }

        # Determine dominant label
        labels = ["positive", "negative", "neutral"]
        scores["label"] = labels[probs.index(max(probs))]

        return scores

    def _aggregate_scores(self, scores: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Aggregate sentiment scores across all articles.

        Computes:
            - Average positive/negative/neutral scores
            - Sentiment momentum (positive - negative)
            - Overall label (Bullish/Bearish/Neutral)
            - Sudden shift detection

        Args:
            scores: List of per-article score dicts.

        Returns:
            Dict with aggregated metrics.
        """
        if not scores:
            return {
                "avg_positive": 0.0,
                "avg_negative": 0.0,
                "avg_neutral": 0.0,
                "sentiment_momentum": 0.0,
                "label": "Neutral",
                "sudden_shift": False,
            }

        positives = [s["positive"] for s in scores]
        negatives = [s["negative"] for s in scores]
        neutrals = [s["neutral"] for s in scores]

        avg_positive = float(np.mean(positives))
        avg_negative = float(np.mean(negatives))
        avg_neutral = float(np.mean(neutrals))

        # Sentiment momentum
        momentum = avg_positive - avg_negative

        # Label
        if momentum > 0.15:
            label = "Bullish"
        elif momentum < -0.15:
            label = "Bearish"
        else:
            label = "Neutral"

        # Sudden shift detection: do last 3 articles diverge from average?
        sudden_shift = False
        if len(scores) >= 4:
            recent_3 = scores[-3:]
            recent_momentum = float(np.mean([s["positive"] for s in recent_3])) - \
                              float(np.mean([s["negative"] for s in recent_3]))
            if abs(recent_momentum - momentum) > 0.3:
                sudden_shift = True

        return {
            "avg_positive": round(avg_positive, 4),
            "avg_negative": round(avg_negative, 4),
            "avg_neutral": round(avg_neutral, 4),
            "sentiment_momentum": round(momentum, 4),
            "label": label,
            "sudden_shift": sudden_shift,
            "article_count": len(scores),
        }

    def _correlate_with_price(
        self,
        sentiment_scores: list[dict[str, Any]],
        price_data: dict[str, Any],
    ) -> str:
        """
        Simple correlation analysis between sentiment and price movement.

        Args:
            sentiment_scores: List of per-article sentiment scores.
            price_data: Price data dict with day_change_pct key.

        Returns:
            Human-readable correlation signal string.
        """
        if not sentiment_scores or not price_data:
            return "Insufficient data for correlation"

        avg_sentiment = float(np.mean([s["positive"] - s["negative"] for s in sentiment_scores]))
        price_change = price_data.get("day_change_pct", 0)

        # Simple directional check
        if isinstance(price_change, (int, float)):
            sentiment_positive = avg_sentiment > 0.1
            price_positive = price_change > 0

            if sentiment_positive and price_positive:
                return "Positive sentiment aligns with price increase — trend confirmation"
            elif not sentiment_positive and not price_positive:
                return "Negative sentiment aligns with price decrease — trend confirmation"
            elif sentiment_positive and not price_positive:
                return "Sentiment leads price — potential bullish divergence"
            elif not sentiment_positive and price_positive:
                return "Sentiment lags price — potential bearish divergence"

        return "No clear signal"
