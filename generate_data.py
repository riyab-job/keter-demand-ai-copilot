import pandas as pd
import numpy as np

def create_keter_sample_data(filename="keter_sku_demand_data.csv"):
    np.random.seed(42)
    months = pd.date_range(start="2025-07-01", periods=12, freq="MS").strftime("%Y-%m-%d").tolist()

    skus = [
        {"SKU_ID": "KTR-1001", "Product_Name": "Deck Box 150 Gal", "Category": "Outdoor Storage", "Unit_Cost": 68.0, "Lead_Time_Days": 14, "Current_Stock": 420},
        {"SKU_ID": "KTR-1002", "Product_Name": "Patio Lounge Set 4-Pc", "Category": "Patio Furniture", "Unit_Cost": 185.0, "Lead_Time_Days": 28, "Current_Stock": 110},
        {"SKU_ID": "KTR-1003", "Product_Name": "Heavy Duty Garage Shelf", "Category": "Garage Organization", "Unit_Cost": 42.0, "Lead_Time_Days": 10, "Current_Stock": 950},
        {"SKU_ID": "KTR-1004", "Product_Name": "Raised Garden Bed", "Category": "Gardening", "Unit_Cost": 34.0, "Lead_Time_Days": 12, "Current_Stock": 610},
        {"SKU_ID": "KTR-1005", "Product_Name": "Outdoor Resin Shed 6x8", "Category": "Outdoor Storage", "Unit_Cost": 410.0, "Lead_Time_Days": 35, "Current_Stock": 48},
        {"SKU_ID": "KTR-1006", "Product_Name": "Cooler Bar Table", "Category": "Patio Furniture", "Unit_Cost": 52.0, "Lead_Time_Days": 15, "Current_Stock": 780},
    ]

    rows = []
    for sku in skus:
        base_demand = np.random.randint(300, 1200)
        for idx, m in enumerate(months):
            promo = 1 if idx in [4, 10] else 0  # Black Friday & Spring Promo
            seasonality = 1.25 if idx in [8, 9, 10, 11] else 0.90
            forecast = int(base_demand * seasonality * (1.30 if promo else 1.0))
            actual = int(forecast * np.random.uniform(0.92, 1.08))

            # Inject realistic supply chain anomalies for the AI Copilot to catch
            if sku["SKU_ID"] == "KTR-1002" and idx >= 8:
                # Severe under-forecasting during spring surge -> stockout risk
                actual = int(forecast * 1.48)
            elif sku["SKU_ID"] == "KTR-1005" and idx >= 7:
                # Chronic over-forecasting (positive bias) -> excess inventory tie-up
                actual = int(forecast * 0.58)
            elif sku["SKU_ID"] == "KTR-1001" and idx == 11:
                # Post-promo demand dip
                actual = int(forecast * 0.65)

            rows.append({
                "SKU_ID": sku["SKU_ID"],
                "Product_Name": sku["Product_Name"],
                "Category": sku["Category"],
                "Month": m,
                "Actual_Sales": actual,
                "Baseline_Forecast": forecast,
                "Promo_Flag": promo,
                "Lead_Time_Days": sku["Lead_Time_Days"],
                "Current_Stock": sku["Current_Stock"],
                "Unit_Cost": sku["Unit_Cost"]
            })

    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)
    print(f"Generated {filename} with {len(df)} rows across {len(skus)} SKUs.")

if __name__ == "__main__":
    create_keter_sample_data()
