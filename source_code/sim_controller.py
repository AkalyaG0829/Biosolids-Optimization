import threading
import time
from datetime import timedelta
import pandas as pd
from .load_data import load_all_data
from .storage_model import STPStorage
from .allocation_model import allocate_biosolids
from .loss_model import nitrogen_loss_fraction, rain_lock
from .carbon_model import (
    synthetic_offset_credit, soc_gain_credit,
    transport_emission_km, leaching_penalty, overflow_penalty
)


class SimulationRunner:
    def __init__(self, use_ml=True):
        self.use_ml = use_ml
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._pause.set()  # initially paused

        # state
        self.current_index = 0
        self.total_days = 0
        self.day = None
        self.running = False

        # outputs
        self.deliveries = []
        self.scores = []
        self.summary = {}

        # load data
        self.n_demand, self.weather, self.farms, self.planting, self.stps, self.config = load_all_data()
        self._init_storages()

    def _init_storages(self):
        self.stp_storages = {
            row["stp_id"]: STPStorage(row["stp_id"], row["storage_max_tons"]) for _, row in self.stps.iterrows()
        }
        self.stp_daily_output = {row["stp_id"]: row["daily_output_tons"] for _, row in self.stps.iterrows()}

    def start(self, speed=1.0):
        with self._lock:
            if self.running:
                return
            self.running = True
            self._stop.clear()
            self._pause.set()
            self.speed = max(0.1, float(speed))
            self.current_index = 0
            self.total_days = len(self.weather)
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def resume(self):
        self._pause.set()

    def pause(self):
        self._pause.clear()

    def stop(self):
        self._stop.set()
        self.running = False
        self._pause.set()

    def step(self):
        # perform single day
        self._run_day(self.current_index)
        self.current_index += 1

    def _run_loop(self):
        while not self._stop.is_set() and self.current_index < len(self.weather):
            # wait until unpaused
            self._pause.wait()
            self._run_day(self.current_index)
            self.current_index += 1
            # sleep scaled by speed
            time.sleep(max(0.01, 1.0 / self.speed))
        self.running = False

    def _run_day(self, idx):
        wrow = self.weather.iloc[idx]
        date = wrow["date"]
        self.day = date

        # add daily output
        for stp_id, storage in self.stp_storages.items():
            storage.add(self.stp_daily_output[stp_id])

        # forecast per farm
        forecast_window = self.weather[(self.weather["date"] >= date) & (self.weather["date"] <= date + timedelta(days=self.config["environmental_thresholds"]["forecast_window_days"] - 1))]
        forecast_mm_by_farm = {}
        farm_zone = self.farms.set_index("farm_id")["zone"].to_dict()
        for farm_id, zone in farm_zone.items():
            today_mm = wrow[zone]
            future_mm = forecast_window[zone].values
            locked = rain_lock(pd.Series(future_mm), threshold_mm=self.config["environmental_thresholds"]["rain_lock_threshold_mm"])
            forecast_mm_by_farm[farm_id] = {"today_mm": today_mm, "locked": locked}

        # daily demand
        if "date" in self.n_demand.columns:
            drow = self.n_demand.loc[self.n_demand["date"] == date]
            if drow.empty:
                daily_demand_series = pd.Series(dtype=float)
            else:
                daily_demand_series = drow.iloc[0].drop(labels=["date"]) if not drow.empty else pd.Series(dtype=float)
        else:
            daily_demand_series = self.n_demand.iloc[0]

        # allocate
        day_deliveries = allocate_biosolids(
            daily_demand_series,
            farms_df=self.farms,
            stps_df=self.stps,
            stp_storages=self.stp_storages,
            config=self.config,
            forecast_mm_by_farm=forecast_mm_by_farm
        )

        # compute metrics per delivery
        for d in day_deliveries:
            n_per_ton = self.config["agronomic_constants"]["nitrogen_content_kg_per_ton_biosolid"]
            soc_factor = self.config["agronomic_constants"]["soil_organic_carbon_gain_kg_co2_per_kg_biosolid"]
            credit_factor = self.config["agronomic_constants"]["synthetic_n_offset_credit_kg_co2_per_kg_n"]
            emission_factor = self.config["logistics_constants"]["diesel_emission_factor_kg_co2_per_km"]
            leach_factor = self.config["agronomic_constants"]["leaching_penalty_kg_co2_per_kg_excess_n"]
            buffer_pct = self.config["agronomic_constants"]["application_buffer_percent"] / 100.0

            applied_n_kg = d["tons_delivered"] * n_per_ton
            loss_frac = nitrogen_loss_fraction(d["rainfall_mm"]) if d.get("rainfall_mm") is not None else 0.0
            effective_n_kg = applied_n_kg * (1 - loss_frac)

            demand_kg = d.get("demand_kgN", 0.0)
            max_allowed_kg = demand_kg * (1 + buffer_pct)
            excess_n_kg = max(0.0, applied_n_kg - max_allowed_kg)

            syn_credit = synthetic_offset_credit(effective_n_kg, credit_factor)
            soc_credit = soc_gain_credit(d["tons_delivered"] * 1000.0, soc_factor)
            transport_cost = transport_emission_km(d["round_trip_km"], emission_factor)
            leach_cost = leaching_penalty(excess_n_kg, leach_factor)

            net = syn_credit + soc_credit - transport_cost - leach_cost

            self.deliveries.append({
                "date": date.strftime("%Y-%m-%d"),
                "stp_id": d["stp_id"],
                "farm_id": d["farm_id"],
                "tons_delivered": round(d["tons_delivered"], 3)
            })

            self.scores.append({
                "date": date.strftime("%Y-%m-%d"),
                "stp_id": d["stp_id"],
                "farm_id": d["farm_id"],
                "applied_n_kg": applied_n_kg,
                "effective_n_kg": effective_n_kg,
                "rainfall_mm": d.get("rainfall_mm"),
                "round_trip_km": d.get("round_trip_km", 0.0),
                "synthetic_credit": syn_credit,
                "soc_credit": soc_credit,
                "transport_cost": transport_cost,
                "leaching_cost": leach_cost,
                "net_carbon": net
            })

        # update summary lightweight
        df_scores = pd.DataFrame(self.scores) if self.scores else pd.DataFrame()
        if not df_scores.empty:
            self.summary = {
                "net_carbon_credit_kg_co2eq": float(df_scores["net_carbon"].sum()),
                "total_effective_n_kg": float(df_scores["effective_n_kg"].sum())
            }

    def status(self):
        return {
            "running": self.running,
            "current_index": int(self.current_index),
            "total_days": int(len(self.weather)),
            "date": self.day.strftime("%Y-%m-%d") if self.day is not None else None,
            "summary": self.summary,
            "live_allocations": self.deliveries[-10:],
        }
