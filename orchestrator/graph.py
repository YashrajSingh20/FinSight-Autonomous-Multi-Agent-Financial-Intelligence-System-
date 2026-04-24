"""
FinSight Orchestrator — LangGraph Supervisor
=============================================
Ties all agents together using a LangGraph StateGraph state machine.

Flow:
    START → harvest_node → [quant_node, sentiment_node] → report_node → END

Conditional logic:
    - If harvest fails completely (no price data), skip to END
    - Quant and sentiment run sequentially (sentiment after quant)
    - Report runs after both quant and sentiment complete

Exposes:
    - run_ticker(ticker) → AgentState
    - run_watchlist() → list[AgentState]
"""

import logging
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.agent1_harvester import DataHarvesterAgent
from agents.agent2_quant import QuantAnalysisAgent
from agents.agent3_sentiment import SentimentAgent
from agents.agent4_report import ReportGeneratorAgent
from config import settings
from storage.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """State schema passed between all nodes in the graph."""

    ticker: str
    price_data: dict
    price_df: Any  # pd.DataFrame — not TypedDict-friendly
    news_articles: list
    sec_filing: dict
    quant_results: dict
    sentiment_results: dict
    report_path: str
    errors: list
    status: str  # "running" | "complete" | "failed"


class FinSightOrchestrator:
    """LangGraph-based orchestrator that runs the full FinSight pipeline."""

    def __init__(self) -> None:
        """Initialize the orchestrator with all agents and compiled graph."""
        logger.info("Initializing FinSight Orchestrator...")

        # Shared ChromaDB store
        self.store = ChromaStore()

        # Initialize agents with shared store
        self.harvester = DataHarvesterAgent(store=self.store)
        self.quant = QuantAnalysisAgent(store=self.store)
        self.sentiment = SentimentAgent(store=self.store)
        self.reporter = ReportGeneratorAgent(store=self.store)

        # Build and compile the graph
        self.graph = self._build_graph()
        logger.info("✓ Orchestrator initialized with compiled LangGraph")

    def _build_graph(self) -> Any:
        """
        Build the LangGraph StateGraph with all nodes and edges.

        Graph structure:
            START → harvest → should_continue? → quant → sentiment → report → END
                                              ↘ END (if harvest failed)

        Returns:
            Compiled StateGraph.
        """
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("harvest", self._harvest_node)
        workflow.add_node("quant", self._quant_node)
        workflow.add_node("sentiment", self._sentiment_node)
        workflow.add_node("report", self._report_node)

        # Add edges
        workflow.add_edge(START, "harvest")

        # Conditional edge: continue or abort based on harvest results
        workflow.add_conditional_edges(
            "harvest",
            self._should_continue,
            {
                "continue": "quant",
                "abort": END,
            },
        )

        workflow.add_edge("quant", "sentiment")
        workflow.add_edge("sentiment", "report")
        workflow.add_edge("report", END)

        return workflow.compile()

    def _should_continue(self, state: AgentState) -> str:
        """
        Decide whether to continue the pipeline after harvest.

        Args:
            state: Current agent state.

        Returns:
            'continue' if price data exists, 'abort' otherwise.
        """
        if not state.get("price_data"):
            logger.warning(
                "Harvest produced no price data for %s — aborting pipeline",
                state.get("ticker", "UNKNOWN"),
            )
            return "abort"
        return "continue"

    def _harvest_node(self, state: AgentState) -> dict[str, Any]:
        """
        Node: Run the Data Harvester Agent.

        Args:
            state: Current agent state with ticker.

        Returns:
            Updated state fields from harvest results.
        """
        ticker = state["ticker"]
        logger.info("[Node: harvest] Running for %s", ticker)

        try:
            result = self.harvester.run(ticker)
            return {
                "price_data": result.get("price_data", {}),
                "price_df": result.get("price_df"),
                "news_articles": result.get("news", []),
                "sec_filing": result.get("sec_filing", {}),
                "errors": state.get("errors", []) + result.get("errors", []),
                "status": "running",
            }
        except Exception as e:
            logger.error("[Node: harvest] Failed for %s: %s", ticker, e)
            return {
                "price_data": {},
                "errors": state.get("errors", []) + [f"Harvest failed: {e}"],
                "status": "failed",
            }

    def _quant_node(self, state: AgentState) -> dict[str, Any]:
        """
        Node: Run the Quantitative Analysis Agent.

        Args:
            state: Current agent state with price data.

        Returns:
            Updated state with quant results.
        """
        ticker = state["ticker"]
        logger.info("[Node: quant] Running for %s", ticker)

        try:
            result = self.quant.run(ticker, price_df=state.get("price_df"))
            return {
                "quant_results": result,
                "errors": state.get("errors", []) + result.get("errors", []),
            }
        except Exception as e:
            logger.error("[Node: quant] Failed for %s: %s", ticker, e)
            return {
                "quant_results": {"risk_score": 50, "risk_label": "Unknown", "errors": [str(e)]},
                "errors": state.get("errors", []) + [f"Quant failed: {e}"],
            }

    def _sentiment_node(self, state: AgentState) -> dict[str, Any]:
        """
        Node: Run the Sentiment Analysis Agent.

        Args:
            state: Current agent state with news articles.

        Returns:
            Updated state with sentiment results.
        """
        ticker = state["ticker"]
        logger.info("[Node: sentiment] Running for %s", ticker)

        try:
            result = self.sentiment.run(
                ticker,
                news_articles=state.get("news_articles"),
                price_data=state.get("price_data"),
            )
            return {
                "sentiment_results": result,
                "errors": state.get("errors", []) + result.get("errors", []),
            }
        except Exception as e:
            logger.error("[Node: sentiment] Failed for %s: %s", ticker, e)
            return {
                "sentiment_results": {"sentiment_label": "Unavailable", "errors": [str(e)]},
                "errors": state.get("errors", []) + [f"Sentiment failed: {e}"],
            }

    def _report_node(self, state: AgentState) -> dict[str, Any]:
        """
        Node: Run the Report Generator Agent.

        Args:
            state: Current agent state with all previous results.

        Returns:
            Updated state with report path.
        """
        ticker = state["ticker"]
        logger.info("[Node: report] Running for %s", ticker)

        try:
            all_outputs = {
                "price_data": state.get("price_data", {}),
                "quant_results": state.get("quant_results", {}),
                "sentiment_results": state.get("sentiment_results", {}),
            }

            # Add sec_filing to price_data for the report
            price_with_filing = dict(state.get("price_data", {}))
            price_with_filing["sec_filing"] = state.get("sec_filing", {})
            all_outputs["price_data"] = price_with_filing

            report_path = self.reporter.run(ticker, all_outputs)
            return {
                "report_path": report_path,
                "status": "complete",
            }
        except Exception as e:
            logger.error("[Node: report] Failed for %s: %s", ticker, e)
            return {
                "report_path": "",
                "errors": state.get("errors", []) + [f"Report failed: {e}"],
                "status": "complete_with_errors",
            }

    def run_ticker(self, ticker: str) -> AgentState:
        """
        Run the full pipeline for a single ticker.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            Final AgentState with all results.
        """
        logger.info("=" * 60)
        logger.info("Running FinSight pipeline for: %s", ticker)
        logger.info("=" * 60)

        initial_state: AgentState = {
            "ticker": ticker,
            "price_data": {},
            "price_df": None,
            "news_articles": [],
            "sec_filing": {},
            "quant_results": {},
            "sentiment_results": {},
            "report_path": "",
            "errors": [],
            "status": "running",
        }

        final_state = self.graph.invoke(initial_state)
        logger.info("Pipeline complete for %s — Status: %s", ticker, final_state.get("status"))
        return final_state

    def run_watchlist(self) -> list[AgentState]:
        """
        Run the full pipeline for all tickers in the watchlist.

        Returns:
            List of final AgentStates, one per ticker.
        """
        logger.info("Starting watchlist pipeline for %d tickers: %s",
                     len(settings.WATCH_LIST), ", ".join(settings.WATCH_LIST))

        results: list[AgentState] = []
        for i, ticker in enumerate(settings.WATCH_LIST, 1):
            logger.info("--- Ticker %d/%d: %s ---", i, len(settings.WATCH_LIST), ticker)
            try:
                state = self.run_ticker(ticker)
                results.append(state)

                # Rate limit protection: wait between tickers for Gemini free tier
                if i < len(settings.WATCH_LIST):
                    logger.info("Waiting 15s before next ticker (rate limit protection)...")
                    time.sleep(15)
            except Exception as e:
                logger.error("Pipeline completely failed for %s: %s", ticker, e)
                results.append({
                    "ticker": ticker,
                    "price_data": {},
                    "price_df": None,
                    "news_articles": [],
                    "sec_filing": {},
                    "quant_results": {},
                    "sentiment_results": {},
                    "report_path": "",
                    "errors": [f"Pipeline failed: {e}"],
                    "status": "failed",
                })

        logger.info("Watchlist pipeline complete: %d/%d tickers processed",
                     len(results), len(settings.WATCH_LIST))
        return results
