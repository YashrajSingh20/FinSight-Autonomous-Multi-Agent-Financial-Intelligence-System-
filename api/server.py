"""
FinSight API Server
====================
FastAPI REST endpoints for the FinSight system.

Endpoints:
    GET  /health          → Health check
    GET  /watchlist        → Current watchlist
    POST /run/{ticker}     → Trigger pipeline for one ticker (async)
    GET  /report/{ticker}  → Download latest PDF report
    GET  /analysis/{ticker}→ Get quant + sentiment results as JSON
    GET  /tickers          → List all tickers with stored data
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from config import settings

logger = logging.getLogger(__name__)

app = FastAPI(
    title="FinSight API",
    description="Multi-Agent Financial Intelligence System REST API",
    version=settings.API_VERSION,
)

# CORS middleware for dashboard access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Track background jobs
_running_jobs: dict[str, dict[str, Any]] = {}


def _run_pipeline_background(ticker: str, job_id: str) -> None:
    """
    Background task to run the full pipeline for a ticker.

    Args:
        ticker: Stock ticker symbol.
        job_id: Unique job identifier for status tracking.
    """
    try:
        _running_jobs[job_id]["status"] = "running"
        _running_jobs[job_id]["started_at"] = datetime.now().isoformat()

        from orchestrator.graph import FinSightOrchestrator
        orchestrator = FinSightOrchestrator()
        result = orchestrator.run_ticker(ticker)

        _running_jobs[job_id]["status"] = "complete"
        _running_jobs[job_id]["completed_at"] = datetime.now().isoformat()
        _running_jobs[job_id]["report_path"] = result.get("report_path", "")
        _running_jobs[job_id]["errors"] = result.get("errors", [])

    except Exception as e:
        logger.error("Background pipeline failed for %s: %s", ticker, e)
        _running_jobs[job_id]["status"] = "failed"
        _running_jobs[job_id]["error"] = str(e)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {
        "status": "ok",
        "version": settings.API_VERSION,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/watchlist")
async def get_watchlist() -> dict[str, Any]:
    """Get the current watchlist configuration."""
    return {
        "watchlist": settings.WATCH_LIST,
        "count": len(settings.WATCH_LIST),
    }


@app.post("/run/{ticker}")
async def run_pipeline(ticker: str, background_tasks: BackgroundTasks) -> dict[str, str]:
    """
    Trigger the full pipeline for a single ticker.

    Runs asynchronously in the background. Returns a job_id to track status.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL').
    """
    ticker = ticker.upper()
    job_id = f"{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    _running_jobs[job_id] = {
        "job_id": job_id,
        "ticker": ticker,
        "status": "queued",
        "queued_at": datetime.now().isoformat(),
    }

    background_tasks.add_task(_run_pipeline_background, ticker, job_id)

    return {
        "job_id": job_id,
        "ticker": ticker,
        "status": "queued",
        "message": f"Pipeline started for {ticker}. Check status at /job/{job_id}",
    }


@app.get("/job/{job_id}")
async def get_job_status(job_id: str) -> dict[str, Any]:
    """
    Check the status of a background pipeline job.

    Args:
        job_id: Job identifier from /run/{ticker} response.
    """
    if job_id not in _running_jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return _running_jobs[job_id]


@app.get("/report/{ticker}")
async def get_report(ticker: str) -> FileResponse:
    """
    Download the latest PDF report for a ticker.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        PDF file as download.
    """
    ticker = ticker.upper()
    output_dir = settings.OUTPUT_DIR

    # Find the latest report for this ticker
    reports = sorted(
        output_dir.glob(f"{ticker}_*.pdf"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not reports:
        raise HTTPException(
            status_code=404,
            detail=f"No report found for {ticker}. Run the pipeline first with POST /run/{ticker}",
        )

    latest_report = reports[0]
    return FileResponse(
        path=str(latest_report),
        filename=latest_report.name,
        media_type="application/pdf",
    )


@app.get("/analysis/{ticker}")
async def get_analysis(ticker: str) -> dict[str, Any]:
    """
    Get the latest quant and sentiment analysis results from ChromaDB.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        JSON with quant and sentiment data.
    """
    ticker = ticker.upper()

    try:
        from storage.chroma_store import ChromaStore
        store = ChromaStore()
        data = store.get_all_for_ticker(ticker)

        if not any(data[k].get("documents") for k in data):
            raise HTTPException(
                status_code=404,
                detail=f"No data found for {ticker}",
            )

        return {
            "ticker": ticker,
            "data": data,
            "retrieved_at": datetime.now().isoformat(),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to retrieve analysis for %s: %s", ticker, e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tickers")
async def list_tickers() -> dict[str, Any]:
    """List all tickers that have data stored in ChromaDB."""
    try:
        from storage.chroma_store import ChromaStore
        store = ChromaStore()
        tickers = store.get_stored_tickers()
        return {
            "tickers": tickers,
            "count": len(tickers),
        }
    except Exception as e:
        logger.error("Failed to list tickers: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
