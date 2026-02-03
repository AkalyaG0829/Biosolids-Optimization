import pandas as pd
from datetime import timedelta
from .storage_model import STPStorage
from .allocation_model import allocate_biosolids
from .loss_model import nitrogen_loss_fraction, rain_lock
from .carbon_model import (
    synthetic_offset_credit, soc_gain_credit,
    transport_emission_km, leaching_penalty, overflow_penalty
)

def run_simulation(n_demand, weather, farms, planting, stps, config):
    # Initialize STP storages
    stp_storages = {
        row["stp_id"]: STPStorage(row["stp_id"], row["storage_max_tons"])
        for _, row in stps.iterrows()
    }
    stp_daily_output = {row["stp_id"]: row["daily_output_tons"] for _, row in stps.iterrows()}

    # Map farm zones for rainfall
    farm_zone = farms.set_index("farm_id")["zone"].to_dict()
    farm_coords = farms.set_index("farm_id")[["lat", "lon"]].to_dict("index")

    # Prepare outputs
    deliveries_records = []
    score_records = []

    # Iterate days
    for _, wrow in weather.iterrows():
        date = wrow["date"]

        # Add daily output to storages
        for stp_id, storage in stp_storages.items():
            storage.add(stp_daily_output[stp_id])

        # Build 5-day forecast per farm
        forecast_window = weather[(weather["date"] >= date) & (weather["date"] <= date + timedelta(days=config["environmental_thresholds"]["forecast_window_days"] - 1))]
        forecast_mm_by_farm = {}
        for farm_id, zone in farm_zone.items():
            today_mm = wrow[zone]
            future_mm = forecast_window[zone].values
            locked = rain_lock(pd.Series(future_mm), threshold_mm=config["environmental_thresholds"]["rain_lock_threshold_mm"])
            forecast_mm_by_farm[farm_id] = {"today_mm": today_mm, "locked": locked}

        # Daily demand vector (kg N) for active farms
        if "date" in n_demand.columns:
            drow = n_demand.loc[n_demand["date"] == date]
            if drow.empty:
                continue
            daily_demand_series = drow.iloc[0].drop(labels=["date"])
        else:
            daily_demand_series = n_demand.iloc[0]  # fallback

        # Allocate biosolids
        day_deliveries = allocate_biosolids(
            daily_demand_series,
            farms_df=farms,
            stps_df=stps,
            stp_storages=stp_storages,
            config=config,
            forecast_mm_by_farm=forecast_mm_by_farm
        )

        # Compute credits/penalties per delivery
        for d in day_deliveries:
            n_per_ton = config["agronomic_constants"]["nitrogen_content_kg_per_ton_biosolid"]
            soc_factor = config["agronomic_constants"]["soil_organic_carbon_gain_kg_co2_per_kg_biosolid"]
            credit_factor = config["agronomic_constants"]["synthetic_n_offset_credit_kg_co2_per_kg_n"]
            emission_factor = config["logistics_constants"]["diesel_emission_factor_kg_co2_per_km"]
            leach_factor = config["agronomic_constants"]["leaching_penalty_kg_co2_per_kg_excess_n"]
            buffer_pct = config["agronomic_constants"]["application_buffer_percent"] / 100.0

            applied_n_kg = d["tons_delivered"] * n_per_ton
            loss_frac = nitrogen_loss_fraction(d["rainfall_mm"])
            effective_n_kg = applied_n_kg * (1 - loss_frac)

            # Demand precision & excess
            demand_kg = d["demand_kgN"]
            max_allowed_kg = demand_kg * (1 + buffer_pct)
            excess_n_kg = max(0.0, applied_n_kg - max_allowed_kg)

            # Credits & penalties
            syn_credit = synthetic_offset_credit(effective_n_kg, credit_factor)
            soc_credit = soc_gain_credit(d["tons_delivered"] * 1000.0, soc_factor)  # tons→kg
            transport_cost = transport_emission_km(d["round_trip_km"], emission_factor)
            leach_cost = leaching_penalty(excess_n_kg, leach_factor)

            net = syn_credit + soc_credit - transport_cost - leach_cost

            deliveries_records.append({
                "date": date.strftime("%Y-%m-%d"),
                "stp_id": d["stp_id"],
                "farm_id": d["farm_id"],
                "tons_delivered": round(d["tons_delivered"], 3)
            })

            score_records.append({
                "date": date.strftime("%Y-%m-%d"),
                "stp_id": d["stp_id"],
                "farm_id": d["farm_id"],
                "applied_n_kg": applied_n_kg,
                "effective_n_kg": effective_n_kg,
                "rainfall_mm": d["rainfall_mm"],
                "round_trip_km": d["round_trip_km"],
                "synthetic_credit": syn_credit,
                "soc_credit": soc_credit,
                "transport_cost": transport_cost,
                "leaching_cost": leach_cost,
                "net_carbon": net
            })

        # Overflow penalties at end of day
        overflow_pen_per_ton = config["environmental_thresholds"]["stp_overflow_penalty_kg_co2_per_ton"]
        for stp_id, storage in stp_storages.items():
            if storage.level > storage.capacity:
                excess = storage.level - storage.capacity
                penalty = overflow_penalty(excess, overflow_pen_per_ton)
                score_records.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "stp_id": stp_id,
                    "farm_id": None,
                    "applied_n_kg": 0.0,
                    "effective_n_kg": 0.0,
                    "rainfall_mm": None,
                    "round_trip_km": 0.0,
                    "synthetic_credit": 0.0,
                    "soc_credit": 0.0,
                    "transport_cost": 0.0,
                    "leaching_cost": penalty,
                    "net_carbon": -penalty
                })
                # Dump excess
                storage.level = storage.capacity

    return pd.DataFrame(deliveries_records), pd.DataFrame(score_records)