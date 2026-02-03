import pandas as pd
import json

def load_all_data():
    n_demand = pd.read_csv("data/daily_n_demand.csv")  # columns: date, F_1000, F_1001, ...
    weather = pd.read_csv("data/daily_weather_2025.csv")  # columns: date, Kuttanad, Palakkad, Highlands, Coastal
    farms = pd.read_csv("data/farm_locations.csv")  # farm_id, zone, area_ha, lat, lon
    planting = pd.read_csv("data/planting_schedule_2025.csv")  # farm_id, crop, plant_date, harvest_date
    stps = pd.read_csv("data/stp_registry.csv")  # stp_id, daily_output_tons, storage_max_tons, lat, lon

    with open("config/config.json", "r") as f:
        config = json.load(f)

    # Normalize dates
    n_demand["date"] = pd.to_datetime(n_demand["date"])
    weather["date"] = pd.to_datetime(weather["date"])
    planting["plant_date"] = pd.to_datetime(planting["plant_date"])
    planting["harvest_date"] = pd.to_datetime(planting["harvest_date"])

    return n_demand, weather, farms, planting, stps, config