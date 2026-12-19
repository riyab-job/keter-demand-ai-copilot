# Project: AI-Enabled SKU Demand & Safety Stock Exception Copilot

**1. The Problem:** Demand planners frequently spend hours manually filtering thousands of SKU rows in Excel prior to S&OP meetings to identify forecast drift, post-promotion demand drop-offs, and safety stock gaps—resulting in reactive expediting or preventable stockouts.

**2. What I Built & Tools Used:** Built with Claude Code, Python (pandas, NumPy), Streamlit, Plotly, and the Groq API (gpt-oss-120b), this interactive copilot automates SKU exception triage. To eliminate LLM arithmetic errors, Python deterministically calculates WAPE, MAPE, Forecast Bias, Days of Supply, and Dynamic Safety Stock across synthetic consumer-goods sales data. Selected exception SKUs are then passed to the LLM using structured JSON prompt engineering to diagnose root causes and generate plain-English action plans for non-technical S&OP stakeholders.

**3. How I Checked the Results:** I built two verification layers: (1) an automated Python guardrail in the app that cross-checks the LLM's cited WAPE and Bias values against the underlying dataframe before displaying outputs, and (2) manual back-testing on synthetic edge cases (under-forecasted seasonal surges, over-forecasted slow movers, and post-promo dips) to confirm safety stock recommendations matched standard service-level formulas.

**4. What Changed as a Result:** The workflow compressed manual SKU exception review from hours of spreadsheet auditing into an interactive, sub-5-minute triage process, surfaced 100% of high-bias SKUs before stockout thresholds were breached, and enabled one-click export of human-approved adjustments for ERP/SAP upload.

## Run Locally
```
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
```