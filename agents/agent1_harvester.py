"""
FinSight Agent 1 — Data Harvester
=================================
Collects real-time financial data from multiple free sources.

Inputs:
    - Ticker symbol (str) or full watchlist from config

Outputs:
    - Dict containing: price_data (DataFrame + summary), news (list[dict]),
      sec_filing (dict), stored to ChromaDB

ChromaDB Collections Written:
    - financial_news (news articles)
    - price_summaries (natural language price summaries)
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Optional

import feedparser
import pandas as pd
import requests
import yfinance as yf

from config import settings
from storage.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


class DataHarvesterAgent:
    """Agent responsible for harvesting stock prices, news, and SEC filings."""

    def __init__(self, store: Optional[ChromaStore] = None) -> None:
        """
        Initialize the data harvester agent.

        Args:
            store: Optional ChromaStore instance. Creates new one if not provided.
        """
        self.store = store or ChromaStore()
        logger.info("DataHarvesterAgent initialized")

    def run(self, ticker: str) -> dict[str, Any]:
        """
        Run the full data harvesting pipeline for a single ticker.

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL').

        Returns:
            Dict with keys: ticker, price_data, price_df, news, sec_filing,
            errors, status.
        """
        logger.info("=== Harvesting data for %s ===", ticker)
        result: dict[str, Any] = {
            "ticker": ticker,
            "price_data": {},
            "price_df": None,
            "news": [],
            "sec_filing": {},
            "errors": [],
            "status": "running",
        }

        # Fetch price data
        try:
            price_data, price_df = self._fetch_price_data(ticker)
            result["price_data"] = price_data
            result["price_df"] = price_df
            logger.info("✓ Price data fetched for %s", ticker)
        except Exception as e:
            error_msg = f"Price data fetch failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        # Fetch news
        try:
            news = self._fetch_news(ticker)
            result["news"] = news
            logger.info("✓ Fetched %d news articles for %s", len(news), ticker)
        except Exception as e:
            error_msg = f"News fetch failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        # Fetch SEC filing
        try:
            filing = self._fetch_sec_filing(ticker)
            result["sec_filing"] = filing
            logger.info("✓ SEC filing data fetched for %s", ticker)
        except Exception as e:
            error_msg = f"SEC filing fetch failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        # Store all data to ChromaDB
        try:
            self._store_all(ticker, result["price_data"], result["news"], result["sec_filing"])
        except Exception as e:
            error_msg = f"ChromaDB storage failed for {ticker}: {e}"
            logger.error(error_msg)
            result["errors"].append(error_msg)

        result["status"] = "complete" if result["price_data"] else "partial"
        return result

    def run_watchlist(self) -> dict[str, Any]:
        """
        Run data harvesting for all tickers in the watchlist.

        Returns:
            Dict mapping ticker symbols to their harvest results.
        """
        logger.info("Starting watchlist harvest for %d tickers", len(settings.WATCH_LIST))
        results: dict[str, Any] = {}

        for ticker in settings.WATCH_LIST:
            try:
                results[ticker] = self.run(ticker)
            except Exception as e:
                logger.error("Complete failure for %s: %s — skipping", ticker, e)
                results[ticker] = {
                    "ticker": ticker,
                    "price_data": {},
                    "price_df": None,
                    "news": [],
                    "sec_filing": {},
                    "errors": [str(e)],
                    "status": "failed",
                }

        logger.info("Watchlist harvest complete: %d tickers processed", len(results))
        return results

    def _fetch_price_data(self, ticker: str) -> tuple[dict[str, Any], pd.DataFrame]:
        """
        Fetch OHLCV price data from yfinance for the past N days.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            Tuple of (summary_dict, DataFrame).
            summary_dict contains: latest_close, day_change_pct, high_90d,
            low_90d, avg_volume, summary_text.
        """
        logger.info("Fetching %d-day price history for %s", settings.STOCK_HISTORY_DAYS, ticker)

        stock = yf.Ticker(ticker)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=settings.STOCK_HISTORY_DAYS)

        df = stock.history(start=start_date.strftime("%Y-%m-%d"), end=end_date.strftime("%Y-%m-%d"))

        if df.empty:
            raise ValueError(f"No price data returned for {ticker}")

        # Compute key metrics
        latest_close = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else latest_close
        day_change_pct = round(((latest_close - prev_close) / prev_close) * 100, 2)
        high_90d = float(df["High"].max())
        low_90d = float(df["Low"].min())
        avg_volume = int(df["Volume"].mean())

        # Natural language summary for ChromaDB
        summary_text = (
            f"{ticker} closed at ${latest_close:.2f} on {df.index[-1].strftime('%Y-%m-%d')}, "
            f"{'up' if day_change_pct >= 0 else 'down'} {abs(day_change_pct):.2f}% from the previous day. "
            f"Over the past {settings.STOCK_HISTORY_DAYS} days, the stock traded between "
            f"${low_90d:.2f} and ${high_90d:.2f} with an average daily volume of {avg_volume:,}."
        )

        summary = {
            "latest_close": latest_close,
            "day_change_pct": day_change_pct,
            "high_90d": high_90d,
            "low_90d": low_90d,
            "avg_volume": avg_volume,
            "summary_text": summary_text,
            "data_points": len(df),
            "date_range": f"{df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}",
        }

        return summary, df

    def _fetch_news(self, ticker: str) -> list[dict[str, str]]:
        """
        Fetch news articles from multiple RSS feeds and deduplicate.

        Sources: Google News RSS, Yahoo Finance RSS, Seeking Alpha RSS.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            List of article dicts with keys: title, summary, source, url, published.
        """
        logger.info("Fetching news for %s from RSS feeds", ticker)

        rss_sources = {
            "Google News": f"https://news.google.com/rss/search?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en",
            "Yahoo Finance": f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
            "Seeking Alpha": f"https://seekingalpha.com/api/sa/combined/{ticker}.xml",
        }

        all_articles: list[dict[str, str]] = []
        seen_titles: set[str] = set()

        for source_name, url in rss_sources.items():
            try:
                feed = feedparser.parse(url)
                for entry in feed.entries[:10]:  # Cap per source
                    title = entry.get("title", "").strip()

                    # Deduplicate by normalized title
                    title_key = title.lower()[:80]
                    if title_key in seen_titles:
                        continue
                    seen_titles.add(title_key)

                    all_articles.append({
                        "title": title,
                        "summary": entry.get("summary", entry.get("description", ""))[:500],
                        "source": source_name,
                        "url": entry.get("link", ""),
                        "published": entry.get("published", ""),
                    })
            except Exception as e:
                logger.warning("RSS feed failed for %s from %s: %s", ticker, source_name, e)
                continue

        # Cap at MAX_NEWS_ARTICLES
        articles = all_articles[: settings.MAX_NEWS_ARTICLES]
        logger.info("Collected %d unique articles for %s", len(articles), ticker)
        return articles

    def _fetch_sec_filing(self, ticker: str) -> dict[str, Any]:
        """
        Fetch latest SEC filing metadata from EDGAR full-text search API.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            Dict with keys: form_type, filing_date, period_of_report,
            company_name, file_url, or empty dict on failure.
        """
        logger.info("Fetching SEC filings for %s", ticker)

        url = "https://efts.sec.gov/LATEST/search-index"
        params = {
            "q": f'"{ticker}"',
            "dateRange": "custom",
            "startdt": (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d"),
            "enddt": datetime.now().strftime("%Y-%m-%d"),
            "forms": "10-K,10-Q",
        }
        headers = {"User-Agent": settings.SEC_USER_AGENT}

        # Try EDGAR full-text search
        try:
            response = requests.get(url, params=params, headers=headers, timeout=15)
            response.raise_for_status()
            data = response.json()

            if data.get("hits", {}).get("hits", []):
                hit = data["hits"]["hits"][0]["_source"]
                return {
                    "form_type": hit.get("form_type", "N/A"),
                    "filing_date": hit.get("file_date", "N/A"),
                    "period_of_report": hit.get("period_of_report", "N/A"),
                    "company_name": hit.get("entity_name", ticker),
                    "file_url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={ticker}&type=10-K&dateb=&owner=include&count=1",
                }
        except Exception as e:
            logger.warning("EDGAR full-text search failed for %s: %s", ticker, e)

        # Fallback: try EDGAR company search API
        try:
            fallback_url = f"https://data.sec.gov/submissions/CIK{ticker}.json"
            resp = requests.get(fallback_url, headers=headers, timeout=15)

            # Try ticker lookup
            ticker_url = "https://www.sec.gov/cgi-bin/browse-edgar"
            params_fb = {
                "company": "",
                "CIK": ticker,
                "type": "10-K",
                "dateb": "",
                "owner": "include",
                "count": "1",
                "search_text": "",
                "action": "getcompany",
                "output": "atom",
            }
            resp2 = requests.get(ticker_url, params=params_fb, headers=headers, timeout=15)

            if resp2.status_code == 200:
                return {
                    "form_type": "10-K",
                    "filing_date": "See SEC EDGAR",
                    "period_of_report": "Latest available",
                    "company_name": ticker,
                    "file_url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={ticker}&type=10-K&dateb=&owner=include&count=1",
                }
        except Exception as e:
            logger.warning("EDGAR fallback also failed for %s: %s", ticker, e)

        return {
            "form_type": "Unavailable",
            "filing_date": "N/A",
            "period_of_report": "N/A",
            "company_name": ticker,
            "file_url": "",
        }

    def _store_all(
        self,
        ticker: str,
        price_data: dict[str, Any],
        news: list[dict[str, str]],
        sec_filing: dict[str, Any],
    ) -> None:
        """
        Persist all harvested data to ChromaDB.

        Args:
            ticker: Stock ticker symbol.
            price_data: Price summary dict from _fetch_price_data.
            news: List of article dicts from _fetch_news.
            sec_filing: SEC filing metadata dict.
        """
        # Store price summary
        if price_data and price_data.get("summary_text"):
            metadata = {k: v for k, v in price_data.items() if k != "summary_text"}
            self.store.store_price_summary(ticker, price_data["summary_text"], metadata)

        # Store news articles
        if news:
            self.store.store_news(ticker, news)

        # Store SEC filing info as analysis
        if sec_filing and sec_filing.get("form_type") != "Unavailable":
            filing_text = (
                f"SEC filing for {ticker}: {sec_filing.get('form_type', 'N/A')} "
                f"filed on {sec_filing.get('filing_date', 'N/A')} "
                f"for period {sec_filing.get('period_of_report', 'N/A')}"
            )
            self.store.store_analysis(ticker, "sec_filing", filing_text, sec_filing)

        logger.info("All data stored to ChromaDB for %s", ticker)
