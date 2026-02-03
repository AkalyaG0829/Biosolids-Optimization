import os
import json
import matplotlib.pyplot as plt
import pandas as pd

from .load_data import load_all_data
from .simulation import run_simulation
from .ml_demand import build_training_frame, train_model, predict_daily_demand


def run_full_pipeline(use_ml=True):
    os.makedirs("outputs/plots", exist_ok=True)

    # 1. Load all base data
    n_demand, weather, farms, planting, stps, config = load_all_data()

    metrics = None
    # 2. Optional AI/ML demand prediction
    if use_ml:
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
    solution_df.to_csv("outputs/solution.csv", index=False)

    summary = {
        "total_synthetic_credit_kg_co2eq": float(score_df["synthetic_credit"].sum()) if not score_df.empty else 0.0,
        "total_soc_credit_kg_co2eq": float(score_df["soc_credit"].sum()) if not score_df.empty else 0.0,
        "total_transport_cost_kg_co2eq": float(score_df["transport_cost"].sum()) if not score_df.empty else 0.0,
        "total_leaching_cost_kg_co2eq": float(score_df["leaching_cost"].sum()) if not score_df.empty else 0.0,
        "net_carbon_credit_kg_co2eq": float(score_df["net_carbon"].sum()) if not score_df.empty else 0.0,
        "total_effective_n_kg": float(score_df["effective_n_kg"].sum()) if not score_df.empty else 0.0
    }
    with open("outputs/summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    # 5. Plot daily net carbon credits
    if not score_df.empty and "date" in score_df.columns:
        daily_net = score_df.groupby("date")["net_carbon"].sum()
        plt.figure(figsize=(10, 4))
        daily_net.plot()
        plt.title("Daily Net Carbon Credits")
        plt.xlabel("Date")
        plt.ylabel("kg CO2 eq")
        plt.tight_layout()
        plt.savefig("outputs/plots/carbon_credits.png")
        plt.close()

    return {"summary": summary, "metrics": metrics, "solution": solution_df, "score": score_df}
