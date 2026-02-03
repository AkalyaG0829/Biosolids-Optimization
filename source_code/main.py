import os
import json
import matplotlib.pyplot as plt
import pandas as pd

from src.load_data import load_all_data
from src.simulation import run_simulation
from src.ml_demand import build_training_frame, train_model, predict_daily_demand

# Ensure outputs folder exists
os.makedirs("outputs/plots", exist_ok=True)

# 1. Load all base data
n_demand, weather, farms, planting, stps, config = load_all_data()

# 2. Optional AI/ML demand prediction toggle
use_ml = True  # set to False if you want to use raw daily_n_demand.csv

if use_ml:
    # Build training frame
    df_train = build_training_frame(n_demand, farms, planting, weather)
    model, metrics = train_model(df_train)
    print(f"ML Demand Model — RMSE: {metrics['rmse']:.2f}, R2: {metrics['r2']:.3f}")

    # Replace n_demand with ML predictions per day
    ml_rows = []
    for date in weather["date"]:
        preds = predict_daily_demand(model, farms, planting, weather, date)
        row = {"date": date}
        row.update(preds.to_dict())
        ml_rows.append(row)
    n_demand = pd.DataFrame(ml_rows)

# 3. Run simulation
solution_df, score_df = run_simulation(n_demand, weather, farms, planting, stps, config)

# 4. Save required outputs
import tempfile
import shutil

# Write to temp file first, then replace (atomic operation)
try:
    temp_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv', dir='outputs')
    solution_df.to_csv(temp_file.name, index=False)
    temp_file.close()
    # Attempt atomic replace
    try:
        os.replace(temp_file.name, "outputs/solution.csv")
    except (OSError, PermissionError):
        # Fallback: copy if replace fails
        shutil.copy2(temp_file.name, "outputs/solution.csv")
        os.unlink(temp_file.name)
except Exception as e:
    # Final fallback: write directly (may fail if file locked)
    print(f"Warning: could not write via temp file: {e}")
    solution_df.to_csv("outputs/solution.csv", index=False)

summary = {
    "total_synthetic_credit_kg_co2eq": float(score_df["synthetic_credit"].sum()),
    "total_soc_credit_kg_co2eq": float(score_df["soc_credit"].sum()),
    "total_transport_cost_kg_co2eq": float(score_df["transport_cost"].sum()),
    "total_leaching_cost_kg_co2eq": float(score_df["leaching_cost"].sum()),
    "net_carbon_credit_kg_co2eq": float(score_df["net_carbon"].sum()),
    "total_effective_n_kg": float(score_df["effective_n_kg"].sum())
}
with open("outputs/summary_metrics.json", "w") as f:
    json.dump(summary, f, indent=2)

# 5. Plot daily net carbon credits
daily_net = score_df.groupby("date")["net_carbon"].sum()
plt.figure(figsize=(10,4))
daily_net.plot()
plt.title("Daily Net Carbon Credits")
plt.xlabel("Date")
plt.ylabel("kg CO2 eq")
plt.tight_layout()
plt.savefig("outputs/plots/carbon_credits.png")
plt.close()

print("Simulation completed successfully.")
print("Outputs generated: outputs/solution.csv, outputs/summary_metrics.json, outputs/plots/carbon_credits.png")