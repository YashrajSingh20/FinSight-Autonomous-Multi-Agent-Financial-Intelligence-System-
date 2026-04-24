"""
FinSight Scheduler
==================
APScheduler-based daily automation for the FinSight pipeline.

Runs the full pipeline on the entire watchlist at SCHEDULE_HOUR daily.
Logs each run's start/end time and success/failure to ./logs/scheduler.log.

Usage:
    python scheduler.py
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from config import settings

# Configure logging
log_file = settings.LOG_DIR / "scheduler.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ],
)
logger = logging.getLogger("finsight.scheduler")


def run_daily_pipeline() -> None:
    """Execute the full FinSight pipeline — called by the scheduler."""
    start_time = datetime.now()
    logger.info("=" * 60)
    logger.info("SCHEDULED RUN STARTED at %s", start_time.strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 60)

    try:
        from orchestrator.graph import FinSightOrchestrator

        orchestrator = FinSightOrchestrator()
        results = orchestrator.run_watchlist()

        # Log summary
        complete = sum(1 for s in results if s.get("status") == "complete")
        total_errors = sum(len(s.get("errors", [])) for s in results)

        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds()

        logger.info("-" * 60)
        logger.info("SCHEDULED RUN COMPLETED at %s", end_time.strftime("%Y-%m-%d %H:%M:%S"))
        logger.info("Duration: %.1f seconds", elapsed)
        logger.info("Results: %d/%d tickers complete, %d total errors",
                     complete, len(results), total_errors)

        for state in results:
            ticker = state.get("ticker", "?")
            status = state.get("status", "unknown")
            report = state.get("report_path", "N/A")
            logger.info("  %s: %s | Report: %s", ticker, status, report)

        logger.info("=" * 60)

    except Exception as e:
        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds()
        logger.error("SCHEDULED RUN FAILED after %.1f seconds: %s", elapsed, e)
        logger.error("=" * 60)


def main() -> None:
    """Start the scheduler with daily pipeline execution."""
    scheduler = BlockingScheduler()

    # Schedule daily run at SCHEDULE_HOUR
    trigger = CronTrigger(hour=settings.SCHEDULE_HOUR, minute=0)
    scheduler.add_job(
        run_daily_pipeline,
        trigger=trigger,
        id="finsight_daily",
        name="FinSight Daily Pipeline",
        misfire_grace_time=3600,  # 1 hour grace period
    )

    # Print startup info
    next_run = trigger.get_next_fire_time(None, datetime.now())
    print(f"""
╔══════════════════════════════════════════════════╗
║         FinSight Scheduler v{settings.API_VERSION}               ║
╠══════════════════════════════════════════════════╣
║  Schedule : Daily at {settings.SCHEDULE_HOUR:02d}:00                       ║
║  Next Run : {next_run.strftime('%Y-%m-%d %H:%M:%S') if next_run else 'N/A':<34} ║
║  Watchlist: {', '.join(settings.WATCH_LIST):<34} ║
║  Log File : {str(log_file):<34} ║
╚══════════════════════════════════════════════════╝

Press Ctrl+C to stop the scheduler.
""")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped by user")
        scheduler.shutdown()
        print("\n✅ Scheduler stopped.")


if __name__ == "__main__":
    main()
