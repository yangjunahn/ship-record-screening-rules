#!/usr/bin/env python3
"""Write a synthetic one-minute record with injected faults, to try the screening without the proprietary records.

The record has the 43 columns that `code/rule_based_screening.py` expects. All values are generated
from simple formulas and random noise; they are not measurements and do not describe a real ship.
Faults of each rule type are injected and listed in `examples/synthetic_faults.csv`.

Usage (from the repository root):
    python examples/make_synthetic_record.py            # writes dataset/Ship A.csv
    python code/rule_based_screening.py --vessels "Ship A"
    python code/plot_flags.py --ships "Ship A" --every 1
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
DAYS = 42
n = DAYS * 1440
t = pd.date_range("2020-01-01", periods=n, freq="min")
minute = np.arange(n)

# voyage pattern: 1 day in port, 6 days at sea, with 30-minute speed ramps
cyc = minute % (7 * 1440)
target = np.where(cyc < 1440, 0.0, 16.0)
sog = np.convolve(target, np.ones(30) / 30, mode="same")
slow = np.cumsum(rng.normal(0, 0.01, n)); slow -= np.convolve(slow, np.ones(720) / 720, mode="same")
at_sea = sog > 1.0
sog = np.where(at_sea, sog + slow + rng.normal(0, 0.08, n), 0.0).clip(0)
stw = np.where(at_sea, sog + 0.4 * np.sin(minute / 900.0) + rng.normal(0, 0.08, n), 0.0)
leg = minute // (7 * 1440)
heading = (np.where(leg % 2 == 0, 90.0, 270.0) + 8 * np.sin(minute / 400.0) + rng.normal(0, 0.4, n)) % 360
speed_ms = sog * 0.5144
lon = 0.0 + np.cumsum(speed_ms * 60 * np.sin(np.radians(heading))) / 111_320.0
lat = 10.0 + np.cumsum(speed_ms * 60 * np.cos(np.radians(heading))) / 110_540.0
lat += rng.normal(0, 2e-6, n); lon += rng.normal(0, 2e-6, n)

power = np.where(at_sea, 6.0 * stw.clip(0) ** 3 * (1 + rng.normal(0, 0.02, n)), 0.0)          # kW
rpm = np.where(at_sea, 3.5 * stw.clip(0) + rng.normal(0, 0.1, n), 0.0)
torque = np.where(rpm > 1, power * 30 / (np.pi * np.maximum(rpm, 1)), 0.0)                     # kNm
fuel = np.where(at_sea, 0.19 * power * (1 + rng.normal(0, 0.02, n)), 0.0)                      # L/h
fwd = 13.0 + rng.normal(0, 0.05, n); aft = 14.5 + rng.normal(0, 0.05, n)
disp = 200_000 + 500 * np.sin(minute / 5000.0) + rng.normal(0, 50, n)

df = pd.DataFrame({
    "UTC": t.strftime("%Y-%m-%d %H:%M:%S"),
    "AFT DRAFT": aft, "HEADING": heading.round(1) % 360, "Latitude (deg)": lat, "Longitude (deg)": lon,
    "SPEED(SOG)": sog.round(2), "DGPS EW": "E", "DGPS NS": "N", "FWD DRAFT": fwd,
    "ME FO FLOW": fuel.round(1), "ME LOAD": (power / 600.0).round(1), "ME RPM": rpm.round(2),
    "ME SHAFT POWER": power.round(0), "ME SHAFT TORQUE": torque.round(1),
    "RUDDER ANGLE": rng.normal(0, 1.5, n).round(1), "SEA WATER TEMP": (20 + 3 * np.sin(minute / 8000.0) + rng.normal(0, 0.15, n)).round(2),
    "SPEED(STW)": stw.round(2), "WIND ANGLE(R)": ((40 * np.sin(minute / 1500.0) + rng.normal(0, 5, n)).round(1) % 360),
    "WIND SPEED(R)": (10 + 3 * np.sin(minute / 2500.0) + rng.normal(0, 0.8, n)).clip(0.1).round(1),
    "VESSELCODE": "SYN", "WIND ANGLE(T)": ((180 + 60 * np.sin(minute / 3000.0) + rng.normal(0, 5, n)).round(1) % 360),
    "WIND SPEED(T)": (14 + 5 * np.sin(minute / 2500.0) + rng.normal(0, 1.0, n)).clip(0.1).round(1),
    "WATER DEPTH-M": np.where(at_sea, np.nan, 25 + rng.normal(0, 1.0, n)).round(1),
    "DISPLACEMENT": disp.round(0), "DEADWEIGHT": (disp - 60_000 + rng.normal(0, 50, n)).round(0),
    "ME SHAFT THRUST": np.where(at_sea, 3000 + rng.normal(0, 50, n), 0.0).round(0),
    "AE FO FLOW": (300 + rng.normal(0, 20, n)).round(1), "AB FO FLOW": (50 + rng.normal(0, 5, n)).clip(0).round(1),
    "MID(P) DRAFT": 13.75 + rng.normal(0, 0.05, n), "MID(S) DRAFT": 13.78 + rng.normal(0, 0.05, n),
    "TRIM": aft - fwd + rng.normal(0, 0.03, n), "ER TEMP": (35 + 2 * np.sin(minute / 6000.0) + rng.normal(0, 0.3, n)).round(2),
    "ME RPM(INT)": rpm.round(0), "ShipName": "Ship A",
    "FORE DRAFT Noon": 13.0, "AFT DRAFT Noon": 14.5, "Trim Noon": 1.5,
    "mwp": 8.0 + np.sin(minute / 4000.0), "sst": 293.0 + 3 * np.sin(minute / 8000.0),
    "v10": 5 * np.sin(minute / 3000.0), "u10": 5 * np.cos(minute / 3000.0),
    "swh": 2.0 + np.sin(minute / 5000.0), "mwd": (180 + 60 * np.sin(minute / 3000.0)) % 360,
})

faults = []
def inject(col, idx, value, kind, note):
    df.loc[idx, col] = value
    faults.append({"rule_type": kind, "column": col, "first_row": int(np.min(idx)), "rows": int(np.size(idx)), "note": note})

sea = np.flatnonzero(at_sea & (sog > 13))
pick = lambda k: np.sort(rng.choice(sea, k, replace=False))
i = pick(150); inject("ME FO FLOW", i, 65535.0, "static limit", "invalid code of the fuel-flow meter")
i = pick(20);  inject("HEADING", i, 400.0, "static limit", "heading outside 0 to 360 deg")
i = pick(25);  inject("FWD DRAFT", i, df.loc[i, "FWD DRAFT"] + 3.0, "spike", "one-minute jump of 3 m")
i = pick(15);  inject("SPEED(SOG)", i, df.loc[i, "SPEED(SOG)"] + 6.0, "rate of change", "one-minute jump of 6 knots")
s = 3 * 1440 + 200; i = np.arange(s, s + 183); inject("SPEED(STW)", i, 0.0, "freezing", "speed log reads 0.0 knots for 183 minutes underway")
s = 10 * 1440 + 300; i = np.arange(s, s + 240); inject("WIND ANGLE(R)", i, 123.0, "freezing", "wind angle repeats one value for 240 minutes")
i = np.flatnonzero((minute >= 29 * 1440) & (minute < 35 * 1440)); inject("ME FO FLOW", i, df.loc[i, "ME FO FLOW"] * 1.9, "relation", "fuel flow scaled by 1.9 for six days")
s = 17 * 1440 + 100; i = np.arange(s, s + 300); inject("TRIM", i, df.loc[i, "TRIM"] + 2.5, "relation", "trim differs from the draught difference by 2.5 m")
s = 24 * 1440 + 500; i = np.arange(s, s + 90); inject("SPEED(STW)", i, df.loc[i, "SPEED(SOG)"] - 8.0, "relation", "STW differs from SOG by 8 knots for 90 minutes")

Path("dataset").mkdir(exist_ok=True)
df.to_csv("dataset/Ship A.csv", index=False)
Path("examples").mkdir(exist_ok=True)
pd.DataFrame(faults).to_csv("examples/synthetic_faults.csv", index=False)
print(f"dataset/Ship A.csv: {n:,} rows, {len(faults)} injected faults (examples/synthetic_faults.csv)")
