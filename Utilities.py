import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from datetime import datetime
import pulp as pl


def create_dfs(initial_path, data_file_dic=None):
    initial_path = fr"{initial_path}\InternationalAirDataCorrected.xlsx"
    if data_file_dic is None:
        sheet_names = pd.ExcelFile(initial_path).sheet_names
        data_dic = {sheet: pd.read_excel(initial_path, sheet_name=sheet) for sheet in sheet_names}
        return data_dic

    return data_file_dic

def _minutes_from_origin(ts: pd.Series, origin: pd.Timestamp) -> pd.Series:
    delta = (ts - origin).dt.total_seconds() / 60.0
    return delta.round().astype("Int64")


def _compute_task_start(row):
    if row['Activity'] == 'Arrival':
        return row['ETA_MIN'] + row['ETA/ETDOffset']
    else:
        return row['ETD_MIN'] + row['ETA/ETDOffset']


def create_task_reference_table(data_dfs: dict[pd.DataFrame], origin: pd.Timestamp) -> pd.DataFrame:
    # ETA/ETD to integer minutes
    turnaround_df = data_dfs['Turnaround']
    turnaround_df['ETA'] = pd.to_datetime(turnaround_df['ETA'])
    turnaround_df['ETD'] = pd.to_datetime(turnaround_df['ETD'])

    # origin = pd.Timestamp(turnaround_df['ETA'].min())
    turnaround_df = turnaround_df.assign(
        ETA_MIN=lambda x: _minutes_from_origin(x['ETA'], origin),
        ETD_MIN=lambda x: _minutes_from_origin(x['ETD'], origin)
    )
    turnaround_df = turnaround_df.drop(columns=['ETA', 'ETD'])
    turnaround_df['key'] = 1

    # crossjoin tables
    arrivaltask_df = data_dfs['ArrivalTaskTemplate']
    arrivaltask_df['Activity'] = 'Arrival'
    arrivaltask_df['key'] = 1
    arrivaltask_df = arrivaltask_df.rename(columns={'ETAOffset': 'ETA/ETDOffset'})

    departuretask_df = data_dfs['DepartureTaskTemplate']
    departuretask_df['Activity'] = 'Departure'
    departuretask_df['key'] = 1
    departuretask_df = departuretask_df.rename(columns={'ETDOffset': 'ETA/ETDOffset'})

    arrival_cross_joined_df = pd.merge(turnaround_df, arrivaltask_df, on='key').drop('key', axis=1)
    departure_cross_joined_df = pd.merge(turnaround_df, departuretask_df, on='key').drop('key', axis=1)

    crossjoined_df = pd.concat([arrival_cross_joined_df, departure_cross_joined_df], ignore_index=True)
    crossjoined_df['Task'] = crossjoined_df.apply(
        lambda row: (f"{row['IncomingCode']} | {row['Description']}" if row['Activity'] == 'Arrival'
                     else f"{row['DepartingCode']} | {row['Description']}"),
        axis=1
    )
    crossjoined_df = crossjoined_df.drop(columns='Description')
    crossjoined_df['TaskStartMin'] = crossjoined_df.apply(_compute_task_start, axis=1)
    crossjoined_df['TaskEndMin'] = crossjoined_df['TaskStartMin'] + crossjoined_df['Duration']

    return crossjoined_df


def overlap_mask(bstarts: np.ndarray, start_val: float, end_val: float, bucket_min: int) -> np.ndarray:
    b_ends = bstarts + bucket_min
    return (start_val < b_ends) & (end_val > bstarts)


def compute_time_origin(shifts: pd.DataFrame, turnarounds: pd.DataFrame) -> pd.Timestamp:
    shift_min = pd.to_datetime(shifts["StartDT"]).min() if not shifts.empty else None
    turn_min = pd.to_datetime(turnarounds["ETA"]).min() if not turnarounds.empty else None
    return min(shift_min, turn_min)


def minutes_since_origin(origin: pd.Timestamp, dt_series: pd.Series) -> pd.Series:
    return (pd.to_datetime(dt_series) - origin).dt.total_seconds() / 60.0


def build_timeline_buckets(tasks: pd.DataFrame, shifts: pd.DataFrame, bucket_size: int) -> np.ndarray:
    lower_time_limit = min(tasks["TaskStartMin"].min(), shifts["ShiftStartMin"].min())
    upper_time_limit = max(tasks["TaskEndMin"].max(), shifts["ShiftEndMin"].max())
    return np.arange(lower_time_limit, upper_time_limit + bucket_size, bucket_size)


def build_timeline_buckets_OT(tasks: pd.DataFrame, shifts: pd.DataFrame, bucket_size: int) -> np.ndarray:
    lower_time_limit = min(tasks["TaskStartMin"].min(), shifts["ShiftStartMin"].min())
    upper_time_limit = max(tasks["TaskEndMin"].max(), shifts["ShiftEndMin"].max())

    # Extend horizon if any early/late OT is possible (so those windows get buckets too)
    if "EarlyStartPossible" in shifts.columns and bool(shifts["EarlyStartPossible"].any()):
        lower_time_limit = lower_time_limit - 120
    if "LateFinishPossible" in shifts.columns and bool(shifts["LateFinishPossible"].any()):
        upper_time_limit = upper_time_limit + 120

    return np.arange(lower_time_limit, upper_time_limit + bucket_size, bucket_size)


def build_demand_curve(tasks: pd.DataFrame, buckets: np.ndarray, bucket_size: int) -> np.ndarray:
    demand = np.zeros(len(buckets), dtype=float)
    for _, row in tasks.iterrows():
        mask = overlap_mask(buckets, row["TaskStartMin"], row["TaskEndMin"], bucket_size)
        demand[mask] += float(row["NrEmployees"])
    return demand


def ot_curve_from_assignments(assignments: pd.DataFrame, buckets: np.ndarray, bucket_min: int) -> np.ndarray:
    """Headcount contributed by OT per bucket (1 per OT bucket row)."""
    if assignments is None or assignments.empty:
        return np.zeros(len(buckets), dtype=float)
    ot = np.zeros(len(buckets), dtype=float)
    # fast lookup: minute -> index
    idx = {int(b): i for i, b in enumerate(buckets)}
    for _, r in assignments.iterrows():
        b0 = int(r["bucket_start_min"])
        b1 = int(r["bucket_end_min"])  # exclusive
        # step by bucket_min from b0 to b1-bucket_min
        for m in range(b0, b1, bucket_min):
            j = idx.get(m, None)
            if j is not None:
                ot[j] += 1.0
    return ot


def build_supply_curve(shifts: pd.DataFrame, buckets: np.ndarray, bucket_size: int) -> np.ndarray:
    supply = np.zeros(len(buckets), dtype=float)
    for _, row in shifts.iterrows():
        mask = overlap_mask(buckets, row["ShiftStartMin"], row["ShiftEndMin"], bucket_size)
        supply[mask] += 1.0
    return supply


def make_stepwise_curve(bucket_size, x: pd.DatetimeIndex, y: np.ndarray):
    x_right = x + pd.to_timedelta(bucket_size, unit="m")
    x_step = np.repeat(np.column_stack([x, x_right]).ravel(), 1)  # flatten left-right pairs
    y_step = np.repeat(y, 2)  # duplicate each y once for left/right

    # x_step needs to be in datetime64 format (Plotly understands it)
    x_step = x_step.reshape(-1)  # flatten
    return x_step, y_step


def find_infeasible_windows(
        buckets: np.ndarray, infeasible_mask: np.ndarray, bucket_size: int, time_origin: pd.Timestamp
):
    idx = np.where(infeasible_mask)[0]
    if idx.size == 0:
        return []

    # Break points between non-consecutive indices
    split_pos = np.where(np.diff(idx) > 1)[0]
    starts = np.insert(idx[split_pos + 1], 0, idx[0])
    ends = np.append(idx[split_pos], idx[-1])

    windows = []
    for s, e in zip(starts, ends):
        start_min = buckets[s]
        end_min = buckets[e] + bucket_size
        windows.append((
            time_origin + pd.to_timedelta(start_min, unit="m"),
            time_origin + pd.to_timedelta(end_min, unit="m"),
        ))
    return windows


def build_ot_masks(shifts: pd.DataFrame, buckets: np.ndarray, bucket_size: int) -> tuple[np.ndarray, np.ndarray]:
    emp, OT_bucket = len(shifts), len(buckets)
    early_masks = np.zeros((emp, OT_bucket), dtype=bool)
    late_masks = np.zeros((emp, OT_bucket), dtype=bool)

    sh = shifts.reset_index(drop=True)

    for i, r in sh.iterrows():
        if bool(r.get("EarlyStartPossible", False)):
            early_masks[i] = overlap_mask(
                buckets,
                float(r["ShiftStartMin"]) - 120.0,
                float(r["ShiftStartMin"]),
                bucket_size,
            )
        if bool(r.get("LateFinishPossible", False)):
            late_masks[i] = overlap_mask(
                buckets,
                float(r["ShiftEndMin"]),
                float(r["ShiftEndMin"]) + 120.0,
                bucket_size,
            )
    return early_masks, late_masks


@dataclass(frozen=True)
class CapacityConfig:
    bucket_size: int = 5
    over_time: bool = True
    solver: str = "cbc"  # greedy | mip
    mip_engine: str = "xpress"
    # cbc | gurobi | gurobi_cmd | cplex | cplex_cmd | mosek | mosek_cmd | glpk | glpk_cmd | highs | xpress
    balance_hours: bool = False  # turn on hierarchical solve (OT first, then balance hours)
    min_employees:bool=False # single-objective: minimise headcount


def parse_args(argv) -> CapacityConfig:
    parser = argparse.ArgumentParser(description="Capacity feasibility chart")
    parser.add_argument("--bucket-min", type=int, help="Bucket size in minutes")
    parser.add_argument("--over-time", action="store_true", help="Enable over-time analysis")

    parser.add_argument("--solver", choices=["greedy", "mip"], default="mip",
                        help="Which solution path to run")

    parser.add_argument("--mip-engine", default="xpress",
                        help="cbc|gurobi|gurobi_cmd|cplex|cplex_cmd|mosek|mosek_cmd|glpk|glpk_cmd|highs|xpress")

    # Mutually exclusive: either hierarchical balance or min-employees
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--balance-hours", action="store_true",
                       help="Hierarchical optimisation: minimise payable OT first, then balance real working hours")
    group.add_argument("--min-employees", "--min_employees", dest="min_employees", action="store_true",
                       help="Single-objective: minimise the number of employees")

    args = parser.parse_args(argv)
    return CapacityConfig(
        bucket_size=args.bucket_min if args.bucket_min is not None else 5,
        over_time=args.over_time,
        solver=args.solver,
        mip_engine=args.mip_engine.lower(),
        balance_hours=bool(args.balance_hours),
        min_employees=bool(args.min_employees),
    )


def build_new_supply_from_summary(
        ot_summary: pd.DataFrame,
        buckets_min: np.ndarray,
        bucket_size: int,
        origin_ts,  # pandas.Timestamp
) -> np.ndarray:
    """
    Compute NEW SUPPLY (roster + OT) per bucket from ot_summary by
    treating each employee's effective coverage as [StartOTDT, EndOTDT).

    Expects ot_summary columns:
      - StartOTDT, EndOTDT  (strings or datetimes)
      - InitialStartDT, InitialEndDT (fallback if OT DTs are missing)

    Returns: length-T float array 'new_supply'
    """
    T = len(buckets_min)
    new_supply = np.zeros(T, dtype=float)
    if ot_summary is None or len(ot_summary) == 0:
        return new_supply

    df = ot_summary.copy()

    # Parse datetimes; ot_summary often formats as "%d/%m/%Y %H:%M"
    df["StartOTDT"] = pd.to_datetime(df["StartOTDT"], dayfirst=True, errors="coerce")
    df["EndOTDT"] = pd.to_datetime(df["EndOTDT"], dayfirst=True, errors="coerce")
    # Fallbacks to initial roster bounds if OT-specific fields are NaT
    if "InitialStartDT" in df.columns:
        df["InitialStartDT"] = pd.to_datetime(df["InitialStartDT"], dayfirst=True, errors="coerce")
        df["StartOTDT"] = df["StartOTDT"].fillna(df["InitialStartDT"])
    if "InitialEndDT" in df.columns:
        df["InitialEndDT"] = pd.to_datetime(df["InitialEndDT"], dayfirst=True, errors="coerce")
        df["EndOTDT"] = df["EndOTDT"].fillna(df["InitialEndDT"])

    # Convert to minute offsets
    start_min = (df["StartOTDT"] - pd.to_datetime(origin_ts)).dt.total_seconds().to_numpy() / 60.0
    end_min = (df["EndOTDT"] - pd.to_datetime(origin_ts)).dt.total_seconds().to_numpy() / 60.0

    # Efficient overlap: for each interval, add +1 to all buckets that intersect [s,e)
    b = buckets_min.astype(float)
    be = b + float(bucket_size)

    for s, e in zip(start_min, end_min):
        if not np.isfinite(s) or not np.isfinite(e) or e <= s:
            continue
        mask = (s < be) & (e > b)  # overlap with [b, b+bucket_size)
        new_supply[mask] += 1.0

    return new_supply


def make_pulp_solver(name="cbc", msg=True, time_limit=None, threads=None):
    name = (name or "cbc").lower()
    try:
        if name in ("xpress",):
            return pl.XPRESS(msg=msg, timeLimit=time_limit)  # needs xpress + license
        if name in ("gurobi", "gurobi_cmd"):
            return pl.GUROBI_CMD(msg=msg, timeLimit=time_limit,
                                 options=[f"Threads={threads}"] if threads else None)
        if name in ("cplex", "cplex_cmd"):
            return pl.CPLEX_CMD(msg=msg, timelimit=time_limit, threads=threads)
        if name in ("glpk", "glpk_cmd"):
            return pl.GLPK_CMD(msg=msg,
                               options=[f"--time={time_limit}"] if time_limit else None)
        if name in ("highs",):
            return pl.HiGHS_CMD(msg=msg, timeLimit=time_limit, threads=threads)
        if name in ("mosek", "mosek_cmd"):
            return pl.MOSEK(msg=msg)
    except Exception:
        pass
    return pl.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, threads=threads)
