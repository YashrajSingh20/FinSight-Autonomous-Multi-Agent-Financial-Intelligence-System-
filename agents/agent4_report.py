"""
FinSight Agent 4 — Report Generator
====================================
Generates professional PDF analyst reports using Groq API (Llama 3.3) and reportlab.

Inputs:
    - Ticker symbol (str)
    - All agent outputs dict (price_data, quant_results, sentiment_results)

Outputs:
    - PDF report saved to OUTPUT_DIR/{ticker}_{date}.pdf
    - Returns file path string
    - Falls back to JSON on Groq/PDF failure

ChromaDB Collections Read:
    - analysis_results (to supplement missing data)
ChromaDB Collections Written:
    - analysis_results (report metadata)
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from config import settings
from storage.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


class ReportGeneratorAgent:
    """Agent for generating professional PDF analyst reports using Groq (Llama 3.3)."""

    def __init__(self, store: Optional[ChromaStore] = None) -> None:
        """
        Initialize the report generator agent.

        Args:
            store: Optional ChromaStore instance. Creates new one if not provided.
        """
        self.store = store or ChromaStore()
        logger.info("ReportGeneratorAgent initialized")

    def run(self, ticker: str, all_agent_outputs: dict[str, Any]) -> str:
        """
        Generate a full analyst report for a ticker.

        Args:
            ticker: Stock ticker symbol.
            all_agent_outputs: Combined outputs from agents 1-3 with keys:
                price_data, quant_results, sentiment_results.

        Returns:
            Path to the generated PDF report, or JSON fallback file.
        """
        logger.info("=== Generating report for %s ===", ticker)

        price_data = all_agent_outputs.get("price_data", {})
        quant_data = all_agent_outputs.get("quant_results", {})
        sentiment_data = all_agent_outputs.get("sentiment_results", {})

        # Generate Gemini analysis
        ai_analysis = ""
        try:
            prompt = self._build_analysis_prompt(ticker, quant_data, sentiment_data, price_data)
            ai_analysis = self._call_groq_api(prompt)
            logger.info("✓ Groq analysis generated for %s", ticker)
        except Exception as e:
            error_msg = f"Groq API failed for {ticker}: {e}"
            logger.error(error_msg)
            ai_analysis = (
                f"[AI analysis unavailable — {e}]\n\n"
                f"Raw data summary:\n"
                f"Risk Score: {quant_data.get('risk_score', 'N/A')} ({quant_data.get('risk_label', 'N/A')})\n"
                f"Sentiment: {sentiment_data.get('sentiment_label', 'N/A')}\n"
                f"RSI: {quant_data.get('technical_indicators', {}).get('rsi', 'N/A')}\n"
            )

        # Generate PDF
        try:
            pdf_path = self._generate_pdf(ticker, ai_analysis, quant_data, sentiment_data, price_data)
            logger.info("✓ PDF report generated: %s", pdf_path)

            # Store report metadata to ChromaDB
            try:
                self.store.store_analysis(
                    ticker,
                    "report",
                    ai_analysis[:1000],  # Store first 1000 chars of analysis
                    {
                        "report_path": str(pdf_path),
                        "generated_at": datetime.now().isoformat(),
                        "risk_score": str(quant_data.get("risk_score", "N/A")),
                        "sentiment_label": sentiment_data.get("sentiment_label", "N/A"),
                    },
                )
            except Exception as e:
                logger.warning("Failed to store report metadata: %s", e)

            return str(pdf_path)

        except Exception as e:
            logger.error("PDF generation failed for %s: %s — saving JSON fallback", ticker, e)
            return self._save_json_fallback(ticker, ai_analysis, all_agent_outputs)

    def _build_analysis_prompt(
        self,
        ticker: str,
        quant_data: dict[str, Any],
        sentiment_data: dict[str, Any],
        price_data: dict[str, Any],
    ) -> str:
        """
        Build a structured prompt for Gemini to synthesize findings.

        Args:
            ticker: Stock ticker symbol.
            quant_data: Quantitative analysis results.
            sentiment_data: Sentiment analysis results.
            price_data: Price data summary.

        Returns:
            Formatted prompt string.
        """
        indicators = quant_data.get("technical_indicators", {})
        forecast = quant_data.get("forecast", {})
        sec_filing = price_data.get("sec_filing", {}) if isinstance(price_data, dict) else {}

        prompt = f"""Analyze the following financial data for {ticker} and provide a comprehensive analyst report.

## PRICE DATA
- Latest Close: ${price_data.get('latest_close', 'N/A')}
- Day Change: {price_data.get('day_change_pct', 'N/A')}%
- 90-Day Range: ${price_data.get('low_90d', 'N/A')} — ${price_data.get('high_90d', 'N/A')}
- Average Volume: {price_data.get('avg_volume', 'N/A'):,}

## TECHNICAL INDICATORS
- RSI (14): {indicators.get('rsi', 'N/A')} ({indicators.get('rsi_signal', 'N/A')})
- MACD Histogram: {indicators.get('macd_histogram', 'N/A')} ({indicators.get('macd_signal', 'N/A')})
- Bollinger Band Position: {indicators.get('bollinger_position', 'N/A')}
- 20-Day MA: ${indicators.get('ma_20', 'N/A')}
- 50-Day MA: ${indicators.get('ma_50', 'N/A')}
- Volume Anomaly: {indicators.get('volume_anomaly', 'N/A')}

## RISK ASSESSMENT
- Risk Score: {quant_data.get('risk_score', 'N/A')}/100 ({quant_data.get('risk_label', 'N/A')})
- Anomalies Detected: {quant_data.get('anomalies', {}).get('anomaly_count', 'N/A')}

## FORECAST (30-Day Prophet)
- Trend: {forecast.get('trend', 'N/A')}
- MAPE Accuracy: {forecast.get('mape', 'N/A')}%

## SENTIMENT ANALYSIS (FinBERT)
- Overall Sentiment: {sentiment_data.get('sentiment_label', 'N/A')}
- Sentiment Momentum: {sentiment_data.get('sentiment_momentum', 'N/A')}
- Sudden Shift Detected: {sentiment_data.get('sudden_shift', 'N/A')}
- Articles Analyzed: {sentiment_data.get('aggregate', {}).get('article_count', 'N/A')}
- Correlation Signal: {sentiment_data.get('correlation_signal', 'N/A')}

## SEC FILINGS
- Latest Filing: {sec_filing.get('form_type', 'N/A')} (Filed: {sec_filing.get('filing_date', 'N/A')})

---

Please provide your analysis in these EXACT sections:

### EXECUTIVE SUMMARY
A 3-4 sentence overview of the stock's current position and outlook.

### KEY RISKS
List the top 3-5 risks based on the data above.

### OPPORTUNITIES
List the top 3-5 opportunities or positive signals.

### 30-DAY OUTLOOK
Your assessment of where the stock is likely headed in the next 30 days, referencing the forecast data.

### RECOMMENDATION
Provide a Buy/Hold/Sell recommendation with a confidence percentage (e.g., "Hold — 72% confidence").
Base this ONLY on the quantitative and sentiment data provided.

IMPORTANT: Frame all outputs as analytical observations only. This is not financial advice."""

        return prompt

    def _call_groq_api(self, prompt: str) -> str:
        """
        Call the Groq API for analysis generation using Llama 3.3 70B.

        Args:
            prompt: The structured analysis prompt.

        Returns:
            Groq's response text.

        Raises:
            Exception if API call fails.
        """
        from groq import Groq

        if not settings.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not configured — check your .env file")

        client = Groq(api_key=settings.GROQ_API_KEY)

        chat_completion = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a senior financial analyst. Be precise, data-driven, and concise. Never give financial advice — frame all outputs as analytical observations only.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            max_tokens=1500,
            temperature=0.3,
        )

        return chat_completion.choices[0].message.content

    def _generate_pdf(
        self,
        ticker: str,
        claude_analysis: str,
        quant_data: dict[str, Any],
        sentiment_data: dict[str, Any],
        price_data: dict[str, Any] = None,
    ) -> Path:
        """
        Generate a professional multi-page PDF report using reportlab.

        Pages:
            1. Header with ticker, date, risk score badge
            2. Claude's written analysis
            3. Key metrics table
            4. 30-day forecast table

        Args:
            ticker: Stock ticker symbol.
            claude_analysis: Claude's analysis text.
            quant_data: Quantitative analysis results.
            sentiment_data: Sentiment analysis results.
            price_data: Optional price data for additional context.

        Returns:
            Path to the saved PDF file.
        """
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
            PageBreak,
        )

        # Output path
        date_str = datetime.now().strftime("%Y%m%d")
        filename = f"{ticker}_{date_str}.pdf"
        output_path = settings.OUTPUT_DIR / filename

        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=72,
        )

        styles = getSampleStyleSheet()
        elements = []

        # Custom styles
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=styles["Title"],
            fontSize=28,
            spaceAfter=6,
            textColor=colors.HexColor("#1a1a2e"),
        )
        subtitle_style = ParagraphStyle(
            "CustomSubtitle",
            parent=styles["Normal"],
            fontSize=12,
            textColor=colors.HexColor("#666666"),
            spaceAfter=20,
        )
        heading_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontSize=16,
            textColor=colors.HexColor("#0f3460"),
            spaceBefore=16,
            spaceAfter=8,
        )
        body_style = ParagraphStyle(
            "BodyText",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            spaceAfter=8,
        )

        # === PAGE 1: Header ===
        elements.append(Paragraph(f"FinSight Analyst Report", title_style))
        elements.append(Paragraph(
            f"{ticker} — {datetime.now().strftime('%B %d, %Y')}",
            subtitle_style,
        ))

        # Risk score badge
        risk_score = quant_data.get("risk_score", "N/A")
        risk_label = quant_data.get("risk_label", "N/A")
        sentiment_label = sentiment_data.get("sentiment_label", "N/A")

        badge_data = [
            ["Risk Score", "Risk Level", "Sentiment", "Forecast"],
            [
                str(risk_score),
                risk_label,
                sentiment_label,
                quant_data.get("forecast", {}).get("trend", "N/A").capitalize(),
            ],
        ]
        badge_table = Table(badge_data, colWidths=[1.5 * inch] * 4)

        risk_color = (
            colors.HexColor("#e74c3c") if risk_label == "High"
            else colors.HexColor("#f39c12") if risk_label == "Medium"
            else colors.HexColor("#27ae60")
        )
        badge_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("FONTSIZE", (0, 1), (-1, 1), 14),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
            ("TOPPADDING", (0, 1), (-1, 1), 12),
            ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
            ("BACKGROUND", (0, 1), (0, 1), risk_color),
            ("TEXTCOLOR", (0, 1), (0, 1), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#1a1a2e")),
        ]))
        elements.append(badge_table)
        elements.append(Spacer(1, 20))

        # Price summary
        if price_data:
            elements.append(Paragraph("Price Summary", heading_style))
            price_text = price_data.get("summary_text", f"Price data for {ticker}")
            elements.append(Paragraph(price_text, body_style))

        elements.append(PageBreak())

        # === PAGE 2: Claude Analysis ===
        elements.append(Paragraph("AI-Powered Analysis", title_style))
        elements.append(Spacer(1, 10))

        # Parse Claude analysis into sections
        for line in claude_analysis.split("\n"):
            line = line.strip()
            if not line:
                elements.append(Spacer(1, 6))
            elif line.startswith("###"):
                elements.append(Paragraph(line.replace("###", "").strip(), heading_style))
            elif line.startswith("##"):
                elements.append(Paragraph(line.replace("##", "").strip(), heading_style))
            elif line.startswith("-") or line.startswith("•"):
                elements.append(Paragraph(f"• {line.lstrip('-•').strip()}", body_style))
            else:
                # Escape XML special characters for reportlab
                safe_line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                elements.append(Paragraph(safe_line, body_style))

        elements.append(PageBreak())

        # === PAGE 3: Key Metrics Table ===
        elements.append(Paragraph("Technical Indicators", heading_style))
        indicators = quant_data.get("technical_indicators", {})

        metrics_data = [
            ["Indicator", "Value", "Signal"],
            ["RSI (14)", str(indicators.get("rsi", "N/A")), indicators.get("rsi_signal", "N/A")],
            ["MACD Histogram", str(indicators.get("macd_histogram", "N/A")), indicators.get("macd_signal", "N/A")],
            ["Bollinger Position", indicators.get("bollinger_position", "N/A"), "—"],
            ["20-Day MA", f"${indicators.get('ma_20', 'N/A')}", "—"],
            ["50-Day MA", f"${indicators.get('ma_50', 'N/A')}", "—"],
            ["Volume Anomaly", str(indicators.get("volume_anomaly", "N/A")), "⚠️" if indicators.get("volume_anomaly") else "✓"],
            ["Current Price", f"${indicators.get('current_price', 'N/A')}", "—"],
        ]

        metrics_table = Table(metrics_data, colWidths=[2.2 * inch, 2.2 * inch, 2 * inch])
        metrics_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8f9fa"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dee2e6")),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        elements.append(metrics_table)
        elements.append(Spacer(1, 20))

        # Sentiment table
        elements.append(Paragraph("Sentiment Analysis", heading_style))
        aggregate = sentiment_data.get("aggregate", {})
        sentiment_table_data = [
            ["Metric", "Value"],
            ["Overall Sentiment", sentiment_data.get("sentiment_label", "N/A")],
            ["Sentiment Momentum", str(sentiment_data.get("sentiment_momentum", "N/A"))],
            ["Avg Positive Score", str(aggregate.get("avg_positive", "N/A"))],
            ["Avg Negative Score", str(aggregate.get("avg_negative", "N/A"))],
            ["Avg Neutral Score", str(aggregate.get("avg_neutral", "N/A"))],
            ["Sudden Shift", str(sentiment_data.get("sudden_shift", "N/A"))],
            ["Articles Analyzed", str(aggregate.get("article_count", "N/A"))],
        ]
        sent_table = Table(sentiment_table_data, colWidths=[3.2 * inch, 3.2 * inch])
        sent_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3460")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8f9fa"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dee2e6")),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        elements.append(sent_table)

        elements.append(PageBreak())

        # === PAGE 4: Forecast Table ===
        elements.append(Paragraph("30-Day Price Forecast", heading_style))
        forecast_values = quant_data.get("forecast", {}).get("forecast_values", [])

        if forecast_values:
            forecast_data = [["Date", "Predicted ($)", "Lower ($)", "Upper ($)"]]
            for fv in forecast_values[:30]:
                forecast_data.append([
                    fv.get("date", "N/A"),
                    str(fv.get("yhat", "N/A")),
                    str(fv.get("yhat_lower", "N/A")),
                    str(fv.get("yhat_upper", "N/A")),
                ])

            fc_table = Table(forecast_data, colWidths=[1.6 * inch] * 4)
            fc_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8f9fa"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dee2e6")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            elements.append(fc_table)
        else:
            elements.append(Paragraph(
                "Forecast data unavailable — Prophet model may not have been run.",
                body_style,
            ))

        # Footer
        elements.append(Spacer(1, 30))
        footer_style = ParagraphStyle(
            "Footer",
            parent=styles["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#999999"),
            alignment=1,
        )
        elements.append(Paragraph(
            f"Generated by FinSight v{settings.API_VERSION} on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            "This is not financial advice — for analytical purposes only.",
            footer_style,
        ))

        # Build PDF
        doc.build(elements)
        return output_path

    def _save_json_fallback(
        self,
        ticker: str,
        claude_analysis: str,
        all_outputs: dict[str, Any],
    ) -> str:
        """
        Save a JSON fallback when PDF generation fails.

        Args:
            ticker: Stock ticker symbol.
            claude_analysis: Claude's analysis text (may be partial).
            all_outputs: All agent outputs.

        Returns:
            Path to the saved JSON file.
        """
        date_str = datetime.now().strftime("%Y%m%d")
        filename = f"{ticker}_{date_str}_fallback.json"
        output_path = settings.OUTPUT_DIR / filename

        # Build JSON-serializable output
        fallback_data = {
            "ticker": ticker,
            "generated_at": datetime.now().isoformat(),
            "claude_analysis": claude_analysis,
            "risk_score": all_outputs.get("quant_results", {}).get("risk_score"),
            "risk_label": all_outputs.get("quant_results", {}).get("risk_label"),
            "sentiment_label": all_outputs.get("sentiment_results", {}).get("sentiment_label"),
            "technical_indicators": all_outputs.get("quant_results", {}).get("technical_indicators", {}),
            "errors": all_outputs.get("errors", []),
            "note": "PDF generation failed — this is a JSON fallback report",
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(fallback_data, f, indent=2, default=str)

        logger.info("JSON fallback saved: %s", output_path)
        return str(output_path)
