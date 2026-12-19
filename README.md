# Project: AI-Enabled SKU Demand & Safety Stock Exception Copilot

**1. The Problem:** Before S&OP meetings, demand planners often spend hours filtering SKU-level data in Excel to find forecast drift, over- and under-forecasting, and safety stock gaps. That work is slow and happens late, which leads to reactive expediting or preventable stockouts.

**2. What I Built & Tools Used:** Using Python (pandas, NumPy), Streamlit, Plotly, and the Groq API (gpt-oss-120b), I built an interactive exception-triage tool on synthetic consumer-goods sales data. Python deterministically calculates WAPE, MAPE, forecast bias, days of supply, and safety stock and flags at-risk SKUs, so the LLM never does arithmetic. For a selected SKU, the LLM receives those computed metrics and returns structured JSON: a plain-English root-cause diagnosis, a recommended action, and a suggested forecast multiplier. Planners then approve SKUs and export the adjustments as a CSV for ERP upload.

**3. How I Checked the Results:** There are two layers. First, a Python guardrail compares the WAPE and bias the LLM cites against the data frame values (within 0.2 percentage points) and checks the multiplier is in a sane range before anything is displayed. Second, I tested the seeded under-forecast case by hand: KTR-1002 (bias −15.7%, stock 110 vs. recommended safety stock 633). I confirmed that the metrics, the diagnosis (demand above forecast, about 3 days of supply) and the safety stock matched my own calculations.

**4. What Changed as a Result:** On the synthetic dataset, the tool automatically flagged the seeded problem SKUs and produced a diagnosis and recommended action in seconds, reducing the manual filtering step. It's a prototype, so I haven't measured real-world time savings, but the approach could be tested on real SKU data.

## Run Locally

Requires a Groq API key (free at console.groq.com), entered in the app sidebar or set as `GROQ_API_KEY`.

    pip install -r requirements.txt
    python generate_data.py
    streamlit run app.py
