"""
FinSight ChromaDB Vector Store
==============================
Persistent vector store wrapper for storing and querying financial data.

Collections:
    - financial_news: News articles with ticker metadata
    - price_summaries: Natural language price summaries
    - analysis_results: Quantitative and sentiment analysis outputs

Reads: Nothing (this is the storage layer)
Writes: All three collections above
"""

import logging
from datetime import datetime
from typing import Any, Optional

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from config import settings

logger = logging.getLogger(__name__)


class ChromaStore:
    """Persistent ChromaDB wrapper for FinSight financial data storage."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        """
        Initialize ChromaDB client and collections.

        Args:
            db_path: Optional override for the database path.
                     Defaults to settings.CHROMA_DB_PATH.
        """
        path = db_path or settings.CHROMA_DB_PATH
        logger.info("Initializing ChromaDB at: %s", path)

        try:
            self._client = chromadb.PersistentClient(path=path)
            self._embedding_fn = SentenceTransformerEmbeddingFunction(
                model_name=settings.EMBEDDING_MODEL
            )

            # Create or get collections
            self.news_collection = self._client.get_or_create_collection(
                name="financial_news",
                embedding_function=self._embedding_fn,
                metadata={"description": "Financial news articles by ticker"},
            )
            self.price_collection = self._client.get_or_create_collection(
                name="price_summaries",
                embedding_function=self._embedding_fn,
                metadata={"description": "Natural language price summaries"},
            )
            self.analysis_collection = self._client.get_or_create_collection(
                name="analysis_results",
                embedding_function=self._embedding_fn,
                metadata={"description": "Quantitative and sentiment analysis"},
            )
            logger.info("ChromaDB initialized with 3 collections")

        except Exception as e:
            logger.error("Failed to initialize ChromaDB: %s", e)
            raise

    def store_news(self, ticker: str, articles: list[dict[str, Any]]) -> int:
        """
        Store news articles for a ticker.

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL').
            articles: List of dicts with keys: title, summary, source, url, published.

        Returns:
            Number of articles successfully stored.
        """
        stored = 0
        for i, article in enumerate(articles):
            try:
                doc_id = f"{ticker}_news_{datetime.now().strftime('%Y%m%d')}_{i}"
                text = f"{article.get('title', '')}. {article.get('summary', '')}"
                metadata = {
                    "ticker": ticker,
                    "source": article.get("source", "unknown"),
                    "url": article.get("url", ""),
                    "published": article.get("published", ""),
                    "stored_at": datetime.now().isoformat(),
                    "type": "news",
                }
                self.news_collection.upsert(
                    ids=[doc_id],
                    documents=[text],
                    metadatas=[metadata],
                )
                stored += 1
            except Exception as e:
                logger.warning("Failed to store news article %d for %s: %s", i, ticker, e)
                continue

        logger.info("Stored %d/%d news articles for %s", stored, len(articles), ticker)
        return stored

    def store_price_summary(
        self, ticker: str, summary_text: str, metadata_dict: dict[str, Any]
    ) -> bool:
        """
        Store a natural language price summary for a ticker.

        Args:
            ticker: Stock ticker symbol.
            summary_text: Natural language description of price action.
            metadata_dict: Additional metadata (latest_close, day_change, etc.).

        Returns:
            True if successful, False otherwise.
        """
        try:
            doc_id = f"{ticker}_price_{datetime.now().strftime('%Y%m%d')}"
            metadata = {
                "ticker": ticker,
                "stored_at": datetime.now().isoformat(),
                "type": "price_summary",
                **{k: str(v) for k, v in metadata_dict.items()},
            }
            self.price_collection.upsert(
                ids=[doc_id],
                documents=[summary_text],
                metadatas=[metadata],
            )
            logger.info("Stored price summary for %s", ticker)
            return True
        except Exception as e:
            logger.error("Failed to store price summary for %s: %s", ticker, e)
            return False

    def store_analysis(
        self,
        ticker: str,
        analysis_type: str,
        content: str,
        metadata_dict: dict[str, Any],
    ) -> bool:
        """
        Store an analysis result (quant or sentiment).

        Args:
            ticker: Stock ticker symbol.
            analysis_type: Type of analysis ('quant', 'sentiment', 'report').
            content: Text content of the analysis.
            metadata_dict: Structured metrics and scores.

        Returns:
            True if successful, False otherwise.
        """
        try:
            doc_id = f"{ticker}_{analysis_type}_{datetime.now().strftime('%Y%m%d')}"
            metadata = {
                "ticker": ticker,
                "analysis_type": analysis_type,
                "stored_at": datetime.now().isoformat(),
                "type": "analysis",
                **{k: str(v) for k, v in metadata_dict.items()},
            }
            self.analysis_collection.upsert(
                ids=[doc_id],
                documents=[content],
                metadatas=[metadata],
            )
            logger.info("Stored %s analysis for %s", analysis_type, ticker)
            return True
        except Exception as e:
            logger.error("Failed to store %s analysis for %s: %s", analysis_type, ticker, e)
            return False

    def query_news(
        self, query: str, ticker: Optional[str] = None, n_results: int = 5
    ) -> dict[str, Any]:
        """
        Query stored news articles by semantic similarity.

        Args:
            query: Search query text.
            ticker: Optional ticker filter.
            n_results: Number of results to return.

        Returns:
            ChromaDB query results dict with documents, metadatas, distances.
        """
        try:
            where_filter = {"ticker": ticker} if ticker else None
            results = self.news_collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter,
            )
            return results
        except Exception as e:
            logger.error("Failed to query news: %s", e)
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    def query_analysis(
        self, ticker: str, n_results: int = 10
    ) -> dict[str, Any]:
        """
        Query all analysis results for a ticker.

        Args:
            ticker: Stock ticker symbol.
            n_results: Maximum number of results.

        Returns:
            ChromaDB query results dict.
        """
        try:
            results = self.analysis_collection.query(
                query_texts=[f"{ticker} financial analysis"],
                n_results=n_results,
                where={"ticker": ticker},
            )
            return results
        except Exception as e:
            logger.error("Failed to query analysis for %s: %s", ticker, e)
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    def get_all_for_ticker(self, ticker: str) -> dict[str, Any]:
        """
        Retrieve all stored data for a given ticker across all collections.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            Dict with keys: news, price_summaries, analyses.
        """
        result: dict[str, Any] = {
            "news": {"documents": [], "metadatas": []},
            "price_summaries": {"documents": [], "metadatas": []},
            "analyses": {"documents": [], "metadatas": []},
        }

        try:
            news = self.news_collection.get(where={"ticker": ticker})
            result["news"] = {
                "documents": news.get("documents", []),
                "metadatas": news.get("metadatas", []),
            }
        except Exception as e:
            logger.warning("Failed to get news for %s: %s", ticker, e)

        try:
            prices = self.price_collection.get(where={"ticker": ticker})
            result["price_summaries"] = {
                "documents": prices.get("documents", []),
                "metadatas": prices.get("metadatas", []),
            }
        except Exception as e:
            logger.warning("Failed to get prices for %s: %s", ticker, e)

        try:
            analyses = self.analysis_collection.get(where={"ticker": ticker})
            result["analyses"] = {
                "documents": analyses.get("documents", []),
                "metadatas": analyses.get("metadatas", []),
            }
        except Exception as e:
            logger.warning("Failed to get analyses for %s: %s", ticker, e)

        return result

    def get_stored_tickers(self) -> list[str]:
        """
        Get a list of all tickers that have data stored in ChromaDB.

        Returns:
            Sorted list of unique ticker symbols.
        """
        tickers: set[str] = set()
        try:
            all_price = self.price_collection.get()
            for meta in all_price.get("metadatas", []):
                if meta and "ticker" in meta:
                    tickers.add(meta["ticker"])
        except Exception as e:
            logger.warning("Failed to enumerate tickers: %s", e)

        return sorted(tickers)
