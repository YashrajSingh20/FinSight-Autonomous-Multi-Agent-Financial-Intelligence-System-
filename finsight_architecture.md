# FinSight — System Architecture & Overview

This document provides a complete breakdown of the **FinSight** platform from scratch. It explains who it is built for, how the multi-agent system works, and details the exact purpose of every file in the codebase.

---

## 🎯 Who is this for and how does it help?

FinSight is an **Autonomous Multi-Agent Financial Intelligence System**. It acts as a tireless team of junior analysts, quants, and report writers working together in a pipeline.

### Target Audiences:
1. **Retail Investors / Day Traders:** Provides institutional-grade analysis (quant models + AI sentiment) in an easy-to-read daily PDF report. Saves hours of manual research.
2. **Quantitative Analysts:** Acts as a baseline pipeline. The modular structure allows quants to easily swap in custom models (replacing Prophet or Isolation Forest) while keeping the data harvesting and reporting intact.
3. **Portfolio Managers:** The Streamlit dashboard provides a high-level, real-time overview of portfolio risk and sentiment shifts across a watchlist.

### The Core Problem it Solves:
Financial data is fragmented. Prices live on exchanges, news lives on media sites, filings live on the SEC, and sentiment is qualitative. **FinSight automates the ingestion, synthesis, and reporting of all these disparate data sources.**

---

## 🏗️ System Workflow (How it works)

When FinSight runs, it executes a strict **State Machine** managed by LangGraph. Think of it as an assembly line where each "Agent" does a specific job and passes the product to the next Agent.

```mermaid
graph TD
    classDef agent fill:#1a1a2e,stroke:#4a4e69,stroke-width:2px,color:#fff;
    classDef db fill:#0f3460,stroke:#e94560,stroke-width:2px,color:#fff;
    classDef user fill:#e94560,stroke:#1a1a2e,stroke-width:2px,color:#fff;

    Start((Trigger: CLI / API / Cron)) --> Harvester
    
    subgraph Multi-Agent Pipeline
        Harvester[Agent 1: Data Harvester<br>yfinance, RSS, SEC]:::agent
        Quant[Agent 2: Quant Analyst<br>Prophet, Isolation Forest]:::agent
        Sentiment[Agent 3: NLP Analyst<br>FinBERT]:::agent
        Reporter[Agent 4: Head Analyst<br>Groq LLM + ReportLab]:::agent
        
        Harvester --> |Price, News, Filings| Quant
        Quant --> |Risk Score, Tech Indicators| Sentiment
        Sentiment --> |Sentiment Label, Momentum| Reporter
    end

    ChromaDB[(ChromaDB Vector Store)]:::db
    
    Harvester -.-> |Store Data| ChromaDB
    Quant -.-> |Store Metrics| ChromaDB
    Sentiment -.-> |Store NLP| ChromaDB
    Reporter -.-> |Store Metadata| ChromaDB
    
    Reporter --> Output[Final Output: PDF Report]:::user
```

### The Step-by-Step Execution:
1. **Trigger:** The system starts via the CLI (`main.py`), the REST API, or the daily Scheduler.
2. **Agent 1 (Harvester):** Wakes up. Scrapes 90 days of Yahoo Finance data, pulls 15 articles from financial RSS feeds, and grabs the latest SEC EDGAR filing. *If this fails, the pipeline aborts (no data).*
3. **Agent 2 (Quant):** Takes the price data. Calculates RSI, MACD, and Bollinger Bands. Runs a Facebook Prophet model for 30-day forecasting and an Isolation Forest model to detect weird trading volumes. Assigns a Risk Score (0-100).
4. **Agent 3 (Sentiment):** Takes the 15 news articles. Runs them locally through the FinBERT machine learning model. Calculates whether the news is Bullish, Bearish, or Neutral, and detects "momentum" (e.g., is sentiment suddenly dropping?).
5. **Agent 4 (Reporter):** Collects EVERYTHING. Sends all the raw data to the **Groq API (Llama 3.3 70B)** with a strict prompt to act as a senior analyst. Takes the LLM's text, combines it with tables of the quant data, and generates a formatted PDF.
6. **Storage:** Throughout this entire process, every agent saves its findings to the local **ChromaDB** vector database so the Dashboard can read it later.

---

## 📁 File-by-File Breakdown

### 1. Configuration & Setup
- `requirements.txt`: The shopping list of Python packages needed (FastAPI, Streamlit, torch, transformers, groq, etc.).
- `.env`: The secret vault. Holds your Groq API key and SEC User Agent. Never pushed to GitHub.
- `config.py`: The brain's rulebook. Loads the `.env` file, sets the `WATCH_LIST`, defines which AI models to use, and sets folder paths. Everything references this file so you only have to change settings in one place.

### 2. The Storage Layer
- `storage/chroma_store.py`: The database manager. Wraps the ChromaDB vector database. It creates three "collections" (tables): one for news, one for price history, and one for final analysis.

### 3. The Agents (The Workers)
- `agents/agent1_harvester.py`: The gatherer. Uses `yfinance`, `feedparser`, and `requests` to get raw data from the internet.
- `agents/agent2_quant.py`: The math nerd. Uses `pandas`, `scikit-learn`, and `prophet` to crunch numbers.
- `agents/agent3_sentiment.py`: The reader. Uses HuggingFace's `transformers` library to load FinBERT into memory and read the news.
- `agents/agent4_report.py`: The writer. Uses the `groq` SDK to talk to Llama 3.3, and `reportlab` to draw the actual PDF document.

### 4. The Orchestrator (The Manager)
- `orchestrator/graph.py`: The supervisor. Uses `langgraph` to define the order in which agents run. It holds the "State" (a dictionary) and passes it from Agent 1 → 2 → 3 → 4. It also contains the logic to abort if Agent 1 fails.

### 5. Entry Points (How you start it)
- `main.py`: The CLI application. This is what runs when you type `python main.py --mode full`. It prints the cool banner and summary tables.
- `scheduler.py`: The robot timer. Uses `APScheduler` to automatically run `main.py`'s logic every day at 8:00 AM.
- `api/server.py`: The web backend. A `FastAPI` server that allows other applications to trigger the pipeline via HTTP requests (e.g., `POST /api/v1/run`).
- `dashboard/app.py`: The frontend UI. A `Streamlit` application that reads from ChromaDB and the `outputs/` folder to show you charts, metrics, and let you download the PDFs.

### 6. Deployment (Docker)
- `Dockerfile`: The blueprint for creating an isolated Linux environment that contains Python 3.10 and all your code.
- `docker-compose.yml`: The deployment script. It spins up 3 separate containers at the same time: The API, the Dashboard, and the Scheduler, linking them together so they share the same database.

---

## 📊 Component Architecture

Here is how the system looks when deployed as a full application:

```mermaid
graph LR
    classDef frontend fill:#e94560,stroke:#1a1a2e,stroke-width:2px,color:#fff;
    classDef backend fill:#0f3460,stroke:#e94560,stroke-width:2px,color:#fff;
    classDef external fill:#1a1a2e,stroke:#4a4e69,stroke-width:2px,color:#fff;

    User([User]) -->|Views UI| Dashboard[Streamlit Dashboard<br>Port 8501]:::frontend
    User -->|Triggers| CLI[CLI main.py]:::frontend
    
    Dashboard -->|REST API| API[FastAPI Server<br>Port 8000]:::backend
    CLI --> Orchestrator
    
    Scheduler[APScheduler]:::backend -->|Cron Job| Orchestrator
    API -->|Async Trigger| Orchestrator
    
    subgraph Backend Core
        Orchestrator[LangGraph Orchestrator]:::backend
        Agents[4x Analysis Agents]:::backend
        Orchestrator --- Agents
    end
    
    Agents -->|Read/Write| DB[(ChromaDB)]:::backend
    Dashboard -->|Read| DB
    
    Agents -->|Fetch| Web[Yahoo, SEC, RSS]:::external
    Agents -->|API Call| Groq[Groq API / Llama 3]:::external
```
