import pandas as pd
from .utils import haversine_km

def nearest_stp(farm_row, stps_df):
    distances = []
    for _, s in stps_df.iterrows():
        km = haversine_km(farm_row["lat"], farm_row["lon"], s["lat"], s["lon"])
        distances.append((s["stp_id"], km))
    return sorted(distances, key=lambda x: x[1])[0]  # (stp_id, km)

def allocate_biosolids(daily_demand_kgN, farms_df, stps_df, stp_storages, config, forecast_mm_by_farm):
    """
    Returns list of deliveries: dicts with date, stp_id, farm_id, tons_delivered, km, rainfall_mm, demand_kgN
    """
    deliveries = []
    truck_capacity_tons = config["logistics_constants"]["truck_capacity_tons"]
    n_per_ton = config["agronomic_constants"]["nitrogen_content_kg_per_ton_biosolid"]
    buffer_pct = config["agronomic_constants"]["application_buffer_percent"] / 100.0

    for farm_id, demand_kgN in daily_demand_kgN.items():
        farm = farms_df.loc[farms_df["farm_id"] == farm_id].iloc[0]
        # Rain-lock check
        if forecast_mm_by_farm[farm_id]["locked"]:
            continue

        # Target N with buffer
        target_n_kg = demand_kgN * (1 + buffer_pct)
        remaining_n_kg = target_n_kg

        # Choose nearest STP to minimize km
        stp_id, one_way_km = nearest_stp(farm, stps_df)
        storage = stp_storages[stp_id]

        # Dispatch trucks until either demand met or storage exhausted
        while remaining_n_kg > 0 and storage.level > 0:
            # Max N per truck
            max_n_kg_per_truck = truck_capacity_tons * n_per_ton
            n_to_deliver = min(remaining_n_kg, max_n_kg_per_truck, storage.level * n_per_ton)
            if n_to_deliver <= 0:
                break
            tons_to_deliver = n_to_deliver / n_per_ton

            used = storage.remove(tons_to_deliver)
            if used <= 0:
                break

            deliveries.append({
                "stp_id": stp_id,
                "farm_id": farm_id,
                "tons_delivered": used,
                "round_trip_km": 2 * one_way_km,
                "rainfall_mm": forecast_mm_by_farm[farm_id]["today_mm"],
                "demand_kgN": demand_kgN
            })
            remaining_n_kg -= used * n_per_ton

    return deliveries
