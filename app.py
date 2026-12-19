import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from groq import Groq

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

st.set_page_config(page_title="Keter AI Demand & Safety Stock Copilot", layout="wide")

# --- 1. DETERMINISTIC SUPPLY CHAIN MATH LAYER (PYTHON) ---
def compute_sku_metrics(df: pd.DataFrame, service_level_z: float = 1.65) -> pd.DataFrame:
    """Computes WAPE, MAPE, Forecast Bias, Safety Stock, and Risk Flags deterministically."""
    summary_rows = []
    for sku_id, group in df.groupby("SKU_ID"):
        group = group.sort_values("Month")
        actual = group["Actual_Sales"].values
        forecast = group["Baseline_Forecast"].values

        abs_error = np.abs(actual - forecast)
        wape = (np.sum(abs_error) / np.sum(actual)) * 100
        mape = np.mean(abs_error / np.maximum(actual, 1)) * 100
        # Positive Bias = Over-forecasting; Negative Bias = Under-forecasting
        bias = ((np.sum(forecast) - np.sum(actual)) / np.sum(actual)) * 100

        avg_monthly_demand = np.mean(actual)
        std_monthly_demand = np.std(actual, ddof=1)
        lead_time_months = group["Lead_Time_Days"].iloc[-1] / 30.0
        current_stock = group["Current_Stock"].iloc[-1]
        unit_cost = group["Unit_Cost"].iloc[-1]

        # Standard Safety Stock Formula: Z * sigma_demand * sqrt(Lead_Time)
        rec_safety_stock = int(np.ceil(service_level_z * std_monthly_demand * np.sqrt(lead_time_months)))
        days_of_supply = int((current_stock / max(avg_monthly_demand, 1)) * 30)

        # Business Rule Flagging
        if current_stock < rec_safety_stock or bias < -15:
            status = "HIGH RISK: Stockout / Under-Forecast"
        elif bias > 15:
            status = "WARNING: Excess Stock / Over-Forecast"
        else:
            status = "HEALTHY"

        summary_rows.append({
            "SKU_ID": sku_id,
            "Product_Name": group["Product_Name"].iloc[0],
            "Category": group["Category"].iloc[0],
            "Avg_Monthly_Sales": round(avg_monthly_demand, 1),
            "WAPE_%": round(wape, 1),
            "MAPE_%": round(mape, 1),
            "Forecast_Bias_%": round(bias, 1),
            "Current_Stock": int(current_stock),
            "Rec_Safety_Stock": rec_safety_stock,
            "Days_of_Supply": days_of_supply,
            "Lead_Time_Days": int(group["Lead_Time_Days"].iloc[-1]),
            "Unit_Cost": unit_cost,
            "Status": status
        })

    return pd.DataFrame(summary_rows)


# --- 2. AI REASONING & VALIDATION LAYER (GROQ API) ---
def analyze_sku_with_llm(sku_row: dict, history_df: pd.DataFrame, api_key: str) -> dict:
    """Uses a Groq-hosted LLM to diagnose root causes and returns structured JSON for deterministic validation."""
    client = Groq(api_key=api_key)

    recent_history = history_df.tail(6)[["Month", "Actual_Sales", "Baseline_Forecast", "Promo_Flag"]].to_dict(orient="records")

    prompt = f"""
You are a Senior Demand Planning & Supply Chain AI Analyst at Keter.
Analyze the following SKU metrics and 6-month sales history. Do NOT invent or recalculate metrics; use the exact numbers provided.

SKU Summary Metrics:
{json.dumps(sku_row, indent=2)}

Last 6 Months History:
{json.dumps(recent_history, indent=2)}

Return ONLY valid JSON with these exact keys:
{{
  "cited_wape": <float matching WAPE_%>,
  "cited_bias": <float matching Forecast_Bias_%>,
  "root_cause_diagnosis": "<2-3 concise sentences explaining the demand/inventory pattern for non-technical S&OP leaders>",
  "recommended_action": "<Concrete action for Demand Planning & Procurement>",
  "suggested_forecast_multiplier": <float between 0.70 and 1.40 to adjust next month's baseline forecast>
}}
"""
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=2000,  # headroom: gpt-oss is a reasoning model
        response_format={"type": "json_object"},
    )
    raw_text = response.choices[0].message.content.strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").replace("json", "", 1).strip()
    return json.loads(raw_text)


def validate_ai_output(sku_row: dict, ai_json: dict) -> tuple[bool, str]:
    """Programmatic guardrail checking that the LLM did not hallucinate key metrics."""
    wape_match = abs(float(ai_json["cited_wape"]) - float(sku_row["WAPE_%"])) < 0.2
    bias_match = abs(float(ai_json["cited_bias"]) - float(sku_row["Forecast_Bias_%"])) < 0.2
    mult_sane = 0.5 <= float(ai_json["suggested_forecast_multiplier"]) <= 1.6

    if wape_match and bias_match and mult_sane:
        return True, "PASSED: AI cited metrics match deterministic Python calculations within tolerance."
    return False, "FAILED: Discrepancy detected between AI output and deterministic dataframe."


# --- 3. STREAMLIT USER INTERFACE ---
st.title("Keter AI Demand Planning & Safety Stock Copilot")
st.caption("Automated SKU Exception Triage, Deterministic KPI Engine, and Validated LLM S&OP Recommendations")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))
    service_level = st.selectbox("Target Service Level", options=[("95% (Z=1.65)", 1.65), ("98% (Z=2.05)", 2.05), ("90% (Z=1.28)", 1.28)], format_func=lambda x: x[0])
    uploaded_file = st.file_uploader("Upload SKU Demand CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif os.path.exists("keter_sku_demand_data.csv"):
    df = pd.read_csv("keter_sku_demand_data.csv")
else:
    st.warning("Please run `generate_data.py` first or upload a SKU CSV file.")
    st.stop()

summary_df = compute_sku_metrics(df, service_level_z=service_level[1])

# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("Portfolio WAPE", f"{summary_df['WAPE_%'].mean():.1f}%")
col2.metric("Avg Forecast Bias", f"{summary_df['Forecast_Bias_%'].mean():.1f}%")
col3.metric("High-Risk SKUs", int((summary_df["Status"].str.contains("HIGH RISK")).sum()))
col4.metric("Over-Forecast SKUs", int((summary_df["Status"].str.contains("WARNING")).sum()))

st.subheader("1. Automated SKU Exception Triage Table")
st.dataframe(summary_df, use_container_width=True)

st.subheader("2. Deep-Dive SKU Diagnostics & AI S&OP Copilot")
selected_sku = st.selectbox("Select SKU to Investigate", summary_df["SKU_ID"].tolist())
sku_meta = summary_df[summary_df["SKU_ID"] == selected_sku].iloc[0].to_dict()
sku_hist = df[df["SKU_ID"] == selected_sku].sort_values("Month")

left_col, right_col = st.columns([1.3, 1])

with left_col:
    fig = px.line(
        sku_hist,
        x="Month",
        y=["Actual_Sales", "Baseline_Forecast"],
        markers=True,
        title=f"{selected_sku} ({sku_meta['Product_Name']}) — Actual vs. Baseline Forecast"
    )
    st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.markdown(f"**Status:** `{sku_meta['Status']}`")
    st.markdown(f"**Current Stock:** {sku_meta['Current_Stock']} units | **Recommended Safety Stock:** {sku_meta['Rec_Safety_Stock']} units")
    st.markdown(f"**WAPE:** {sku_meta['WAPE_%']}% | **Forecast Bias:** {sku_meta['Forecast_Bias_%']}%")

    if st.button("Generate AI Root-Cause & S&OP Action Plan"):
        if not api_key:
            st.error("Please enter your Groq API key in the sidebar.")
        else:
            with st.spinner("Analyzing SKU patterns with Groq..."):
                try:
                    ai_result = analyze_sku_with_llm(sku_meta, sku_hist, api_key)
                except Exception as e:
                    st.error(f"LLM call failed: {type(e).__name__}: {e}")
                    st.stop()
                is_valid, validation_msg = validate_ai_output(sku_meta, ai_result)

                if is_valid:
                    st.success(f"Validation Guardrail: {validation_msg}")
                else:
                    st.error(f"Validation Guardrail: {validation_msg}")

                st.markdown("#### Root-Cause Diagnosis")
                st.write(ai_result["root_cause_diagnosis"])
                st.markdown("#### Recommended S&OP Action")
                st.info(ai_result["recommended_action"])
                st.metric("Suggested Forecast Multiplier", f"{ai_result['suggested_forecast_multiplier']}x")

st.subheader("3. Human-in-the-Loop Approval & SAP/ERP Export")
approved_skus = st.multiselect("Select SKUs approved for Safety Stock & Forecast update:", summary_df["SKU_ID"].tolist(), default=summary_df[summary_df["Status"] != "HEALTHY"]["SKU_ID"].tolist())
export_df = summary_df[summary_df["SKU_ID"].isin(approved_skus)]
st.download_button(
    label="Download Approved S&OP Adjustments (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8"),
    file_name="keter_approved_sop_adjustments.csv",
    mime="text/csv"
)