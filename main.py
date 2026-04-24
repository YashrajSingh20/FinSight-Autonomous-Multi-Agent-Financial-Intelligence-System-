"""
FinSight — Main Entry Point
============================
Single entry point to run the FinSight pipeline.

Modes:
    --mode test --ticker AAPL  →  Smoke test Agent 1 on one ticker
    --mode full                →  Full pipeline on entire watchlist

Usage:
    python main.py --mode test --ticker AAPL
    python main.py --mode full
"""

import argparse
import logging
import sys
import io
from datetime import datetime

# Fix Windows encoding — force UTF-8 stdout
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(settings.LOG_DIR / "finsight.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("finsight.main")


def print_banner() -> None:
    """Print the FinSight startup banner."""
    banner = f"""
+==============================================================+
|                                                              |
|     FINSIGHT                                                 |
|     Multi-Agent Financial Intelligence System v{settings.API_VERSION}         |
|                                                              |
+==============================================================+

  Watchlist : {', '.join(settings.WATCH_LIST)}
  Model     : {settings.GROQ_MODEL}
  Output    : {settings.OUTPUT_DIR}
  Time      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    print(banner)


def run_test_mode(ticker: str) -> None:
    """
    Run smoke test — only Agent 1 (Data Harvester) on a single ticker.

    Args:
        ticker: Stock ticker symbol to test.
    """
    print(f"\n🧪 TEST MODE — Running Agent 1 (Data Harvester) on {ticker}\n")

    from agents.agent1_harvester import DataHarvesterAgent

    agent = DataHarvesterAgent()
    result = agent.run(ticker)

    # Print results
    print("\n" + "=" * 60)
    print(f"📊 HARVEST RESULTS FOR {ticker}")
    print("=" * 60)

    price = result.get("price_data", {})
    if price:
        print(f"\n💰 Price Data:")
        print(f"   Latest Close : ${price.get('latest_close', 'N/A'):.2f}")
        print(f"   Day Change   : {price.get('day_change_pct', 'N/A')}%")
        print(f"   90-Day High  : ${price.get('high_90d', 'N/A'):.2f}")
        print(f"   90-Day Low   : ${price.get('low_90d', 'N/A'):.2f}")
        print(f"   Avg Volume   : {price.get('avg_volume', 0):,}")
        print(f"   Data Points  : {price.get('data_points', 0)}")
    else:
        print("\n❌ No price data retrieved")

    news = result.get("news", [])
    print(f"\n📰 News Articles: {len(news)} collected")
    for i, article in enumerate(news[:5], 1):
        print(f"   {i}. [{article.get('source', '?')}] {article.get('title', 'N/A')[:80]}")
    if len(news) > 5:
        print(f"   ... and {len(news) - 5} more")

    filing = result.get("sec_filing", {})
    print(f"\n📋 SEC Filing: {filing.get('form_type', 'N/A')} (Filed: {filing.get('filing_date', 'N/A')})")

    errors = result.get("errors", [])
    if errors:
        print(f"\n⚠️  Errors ({len(errors)}):")
        for err in errors:
            print(f"   - {err}")

    print(f"\n✅ Status: {result.get('status', 'unknown')}")
    print(f"📁 Data stored to ChromaDB at: {settings.CHROMA_DB_PATH}")
    print()


def run_full_mode() -> None:
    """Run the full FinSight pipeline on the entire watchlist."""
    print(f"\n🚀 FULL MODE — Running complete pipeline on {len(settings.WATCH_LIST)} tickers\n")

    from orchestrator.graph import FinSightOrchestrator

    orchestrator = FinSightOrchestrator()
    results = orchestrator.run_watchlist()

    # Print summary table
    print("\n" + "=" * 80)
    print("📊 FINSIGHT PIPELINE SUMMARY")
    print("=" * 80)
    print(f"{'Ticker':<8} {'Risk Score':<12} {'Risk':<8} {'Sentiment':<12} {'Report':<35} {'Status'}")
    print("-" * 80)

    for state in results:
        ticker = state.get("ticker", "?")
        quant = state.get("quant_results", {})
        sentiment = state.get("sentiment_results", {})

        risk_score = quant.get("risk_score", "N/A")
        risk_label = quant.get("risk_label", "N/A")
        sent_label = sentiment.get("sentiment_label", "N/A")
        report = state.get("report_path", "N/A")
        status = state.get("status", "unknown")

        # Truncate report path for display
        report_display = report if len(str(report)) <= 33 else f"...{str(report)[-30:]}"

        print(f"{ticker:<8} {str(risk_score):<12} {risk_label:<8} {sent_label:<12} {report_display:<35} {status}")

    print("-" * 80)
    total_errors = sum(len(s.get("errors", [])) for s in results)
    complete = sum(1 for s in results if s.get("status") == "complete")
    print(f"\n✅ Complete: {complete}/{len(results)} | ⚠️  Total errors: {total_errors}")
    print(f"📁 Reports saved to: {settings.OUTPUT_DIR}")
    print()


def main() -> None:
    """Parse arguments and run the appropriate mode."""
    parser = argparse.ArgumentParser(
        description="FinSight — Multi-Agent Financial Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode test --ticker AAPL   Smoke test on Apple
  python main.py --mode full                 Full pipeline on watchlist
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["test", "full"],
        required=True,
        help="Run mode: 'test' for single-ticker smoke test, 'full' for complete pipeline",
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default="AAPL",
        help="Ticker symbol for test mode (default: AAPL)",
    )

    args = parser.parse_args()

    # Print banner
    print_banner()

    # Validate config
    warnings = settings.validate()
    if warnings:
        print("⚠️  Configuration Warnings:")
        for w in warnings:
            print(f"   {w}")
        print()

    # Run
    start_time = datetime.now()

    if args.mode == "test":
        run_test_mode(args.ticker.upper())
    elif args.mode == "full":
        run_full_mode()

    elapsed = datetime.now() - start_time
    print(f"⏱️  Total time: {elapsed.total_seconds():.1f}s")


if __name__ == "__main__":
    main()
