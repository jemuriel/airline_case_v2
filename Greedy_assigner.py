# Greedy_assigner.py
import numpy as np
import pandas as pd

from Utilities import build_ot_masks


class GreedyAssigner:
    """
    Encapsulates the greedy OT assignment logic.
    Use:
        ga = GreedyAssigner(demand, supply, shifts, buckets, bucket_size, employee_col="EmployeeName", ot_cap_min=120)
        ga.run()
        # results:
        ga.ot_used, ga.unmet_after_ot, ga.assignments_df, ga.employee_pay_df
    """
    def __init__(
        self,
        demand: np.ndarray,
        supply: np.ndarray,
        shifts: pd.DataFrame,      # cols: EmployeeName, ShiftStartMin, ShiftEndMin, EarlyStartPossible, LateFinishPossible
        buckets: np.ndarray,       # bucket start minutes
        bucket_size: int,
        employee_col: str = "EmployeeName",
        ot_cap_min: int = 120,     # WORKED OT cap per employee (early+late combined)
    ):
        self.demand = demand
        self.supply = supply
        self.shifts = shifts
        self.buckets = buckets
        self.bucket_size = bucket_size
        self.employee_col = employee_col
        self.ot_cap_min = ot_cap_min

        # outputs (populated by run())
        self.ot_used = None
        self.unmet_after_ot = None
        self.assignments_df = None
        self.employee_pay_df = None

    def marginal_paid_cost_factory(self, bucket_size, early_worked_b, late_worked_b):
        def marginal_paid_cost(e: int, window: str) -> int:
            worked_b = early_worked_b if window == "early" else late_worked_b
            worked_now_min = worked_b[e] * bucket_size
            if worked_now_min == 0:
                # opening a new window ⇒ pay jumps from 0 to 60
                return 60
            new_worked_min = worked_now_min + bucket_size
            return max(0, new_worked_min - 60)
        return marginal_paid_cost

    def run(self):
        demand = self.demand
        supply = self.supply
        shifts = self.shifts
        buckets = self.buckets
        bucket_size = self.bucket_size
        employee_col = self.employee_col
        ot_cap_min = self.ot_cap_min

        T = len(buckets)
        E = len(shifts)
        cap_buckets = int(ot_cap_min // bucket_size)

        shortfall = np.maximum(0.0, demand - supply)
        ot_used = np.zeros(T, dtype=float)

        early_masks, late_masks = build_ot_masks(shifts, buckets, bucket_size)
        allowed = (early_masks | late_masks)

        sh = shifts.reset_index(drop=True)

        # Per-employee state (in BUCKETS)
        remaining = np.full(E, cap_buckets, dtype=int)
        early_worked_b = np.zeros(E, dtype=int)
        late_worked_b = np.zeros(E, dtype=int)

        # NEW: enforce at most one assignment per (employee, bucket)
        used_in_bucket = np.zeros((E, T), dtype=bool)

        rows = []

        marginal_paid_cost = self.marginal_paid_cost_factory(bucket_size, early_worked_b, late_worked_b)

        # Allocate by descending shortfall; per bucket pick cheapest marginal payable increase
        for t in np.argsort(-shortfall):
            need = int(np.ceil(shortfall[t]))
            if need <= 0:
                continue

            for _ in range(need):
                cand = []
                for e in range(E):
                    if remaining[e] <= 0:
                        continue
                    if used_in_bucket[e, t]:  # NEW: already assigned this employee at this bucket
                        continue
                    if not allowed[e, t]:
                        continue

                    opts = []
                    if early_masks[e, t]:
                        opts.append("early")
                    if late_masks[e, t]:
                        opts.append("late")
                    if not opts:
                        continue

                    mc_opts = [(w, marginal_paid_cost(e, w)) for w in opts]
                    w_best, mc_best = min(mc_opts, key=lambda x: x[1])

                    # tie-breaks: prefer already-open window, then earlier ShiftEndMin, then by name (stable)
                    already_open = (early_worked_b[e] if w_best == "early" else late_worked_b[e]) > 0
                    cand.append((
                        mc_best,
                        not already_open,
                        float(sh.loc[e, "ShiftEndMin"]),
                        str(sh.loc[e, employee_col]),
                        e,
                        w_best
                    ))

                if not cand:
                    break

                cand.sort()
                mc, _not_open, _end, _nm, e_sel, w_sel = cand[0]

                # assign one WORK bucket to (e_sel, w_sel) at bucket t
                remaining[e_sel] -= 1
                ot_used[t] += 1.0
                shortfall[t] -= 1.0
                used_in_bucket[e_sel, t] = True  # NEW: mark this employee as used in bucket t

                if w_sel == "early":
                    early_worked_b[e_sel] += 1
                else:
                    late_worked_b[e_sel] += 1

                rows.append({
                    employee_col: sh.loc[e_sel, employee_col],
                    "bucket_start_min": float(buckets[t]),
                    "bucket_end_min": float(buckets[t] + bucket_size),
                    "minutes": int(bucket_size),  # WORKED minutes added
                    "window_type": w_sel,
                    "marginal_paid_min": int(mc),
                })

                if shortfall[t] <= 0:
                    break

            if shortfall[t] < 0:
                shortfall[t] = 0.0

        assignments = pd.DataFrame(
            rows,
            columns=[employee_col, "bucket_start_min", "bucket_end_min", "minutes", "window_type", "marginal_paid_min"]
        )

        # Per-employee WORKED and PAYABLE minutes with 60-min minimum per used window
        early_worked_min = (early_worked_b * bucket_size).astype(int)
        late_worked_min = (late_worked_b * bucket_size).astype(int)

        early_paid_min = np.where(early_worked_min > 0, np.maximum(60, early_worked_min), 0)
        late_paid_min = np.where(late_worked_min > 0, np.maximum(60, late_worked_min), 0)

        employee_pay_sum = pd.DataFrame({
            employee_col: sh[employee_col].tolist(),
            "EarlyWorkedMin": early_worked_min,
            "LateWorkedMin": late_worked_min,
            "TotalWorkedMin": (early_worked_min + late_worked_min).astype(int),
            "EarlyPaidMin": early_paid_min.astype(int),
            "LatePaidMin": late_paid_min.astype(int),
            "TotalPaidMin": (early_paid_min + late_paid_min).astype(int),
        })

        # set outputs
        self.ot_used = ot_used
        self.unmet_after_ot = shortfall
        self.assignments_df = assignments
        self.employee_pay_df = employee_pay_sum


import pandas as pd
import numpy as np
from collections import defaultdict

def assign_whole_tasks_with_reassignment(
    shifts: pd.DataFrame,
    tasks_df: pd.DataFrame,
    origin_ts,
    *,
    employee_col: str = "EmployeeName",
    shift_start_col: str = "ShiftStartMin",
    shift_end_col: str   = "ShiftEndMin",
    task_name_col: str   = "Task",
    task_start_col: str  = "TaskStartMin",
    task_end_col: str    = "TaskEndMin",
    task_required_col: str = "NrEmployees",
    ot_assignments: pd.DataFrame | None = None,   # optional: merged OT windows from greedy
    strict: bool = True,
):
    """Whole-task assignment with reassignment/backtracking (augmenting paths)."""

    if tasks_df is None or tasks_df.empty:
        return (pd.DataFrame(columns=[employee_col,"task","start_time","end_time"]),
                pd.DataFrame(columns=["task","task_start_min","task_end_min","needed","assigned","deficit"]))

    # --- Build availability = union(shifts, OT) and merge contiguous pieces
    def _merge(iv):
        if not iv: return []
        iv = sorted(iv)
        out = [iv[0]]
        for s,e in iv[1:]:
            ps,pe = out[-1]
            if s <= pe + 1e-6:   # tolerate micro gaps
                out[-1][1] = max(pe, e)
            else:
                out.append([s,e])
        return out

    avail = defaultdict(list)
    sh = shifts[[employee_col, shift_start_col, shift_end_col]].copy()
    sh[shift_start_col] = sh[shift_start_col].astype(float)
    sh[shift_end_col]   = sh[shift_end_col].astype(float)
    for _, r in sh.iterrows():
        s,e = float(r[shift_start_col]), float(r[shift_end_col])
        if e > s: avail[str(r[employee_col])].append([s,e])

    if ot_assignments is not None and not ot_assignments.empty:
        tmp = ot_assignments[[employee_col,"bucket_start_min","bucket_end_min"]].dropna().copy()
        tmp["bucket_start_min"] = tmp["bucket_start_min"].astype(float)
        tmp["bucket_end_min"]   = tmp["bucket_end_min"].astype(float)
        for emp, grp in tmp.groupby(employee_col, sort=False):
            segs = grp.sort_values(["bucket_start_min","bucket_end_min"]).loc[:,["bucket_start_min","bucket_end_min"]].to_numpy()
            # merge greedy buckets into spans
            s=e=None
            for cs,ce in segs:
                if s is None: s,e = cs,ce
                elif cs <= e + 1e-6: e = max(e, ce)
                else:
                    if e > s: avail[str(emp)].append([s,e])
                    s,e = cs,ce
            if s is not None and e > s: avail[str(emp)].append([s,e])

    for emp in list(avail.keys()):
        avail[emp] = _merge(avail[emp])

    # --- Expand tasks into "slots" (one row per required employee)
    tdf = tasks_df[[task_name_col, task_start_col, task_end_col, task_required_col]].copy()
    tdf[task_start_col] = tdf[task_start_col].astype(float)
    tdf[task_end_col]   = tdf[task_end_col].astype(float)
    tdf[task_required_col] = tdf[task_required_col].astype(int)

    slots = []  # list of dicts with id, task, s, e
    for i, r in tdf.iterrows():
        s, e, k = float(r[task_start_col]), float(r[task_end_col]), int(r[task_required_col])
        for j in range(k):
            slots.append({"slot_id": f"{i}:{j}", "task": str(r[task_name_col]), "s": s, "e": e, "task_idx": i})
    # helper to check coverage by union of intervals
    def _covered(iv, s, e):
        return any(a <= s + 1e-6 and b >= e - 1e-6 for a,b in iv)

    # Precompute eligible employees and a “slack” score per slot
    elig = {}
    slack_score = {}
    for sl in slots:
        s, e = sl["s"], sl["e"]
        cand = []
        for emp, iv in avail.items():
            if _covered(iv, s, e):
                # slack = smallest extra minutes in any interval that covers [s,e)
                slack = min((b - a) - (e - s) for a,b in iv if a <= s + 1e-6 and b >= e - 1e-6)
                cand.append((slack, emp))
        cand.sort()  # tightest first
        elig[sl["slot_id"]] = [emp for _, emp in cand]
        slack_score[sl["slot_id"]] = cand[0][0] if cand else float("inf")

    # Order slots: fewest candidates first (then earliest end, then longest)
    slots.sort(key=lambda x: (len(elig[x["slot_id"]]), x["e"], -(x["e"]-x["s"])))

    # Per-employee current assignments (list of slots), and quick overlap check
    emp_taken = defaultdict(list)  # emp -> list of slot_id
    def _overlap(a, b):
        return not (a["e"] <= b["s"] or a["s"] >= b["e"])

    def _can_place(emp, slot, except_slot=None):
        for sid in emp_taken[emp]:
            if except_slot is not None and sid == except_slot:  # used for reassignment step
                continue
            if _overlap(slot, next_sl[sid]):  # next_sl is defined later
                return False
        return True

    # Build quick lookup for slots by id
    next_sl = {sl["slot_id"]: sl for sl in slots}

    # DFS to place a slot, possibly by moving conflicting slots around (augmenting path)
    def dfs_place(slot_id, seen_emps:set) -> bool:
        slot = next_sl[slot_id]
        for emp in elig[slot_id]:
            if emp in seen_emps:
                continue
            seen_emps.add(emp)
            if _can_place(emp, slot):
                emp_taken[emp].append(slot_id)
                return True
            # try to move away conflicting slots on this emp
            conflicts = [sid for sid in emp_taken[emp] if _overlap(slot, next_sl[sid])]
            movable = True
            for sid in conflicts:
                # try to relocate sid to another employee
                if dfs_relocate(sid, {emp}):
                    continue
                movable = False
                break
            if movable:
                # all conflicts moved; take this emp for current slot
                emp_taken[emp].append(slot_id)
                return True
        return False

    def dfs_relocate(slot_id, locked_emps:set) -> bool:
        """Try to move an already-assigned slot to a different employee."""
        slot = next_sl[slot_id]
        for emp in elig[slot_id]:
            if emp in locked_emps:
                continue
            # if this emp can take it without causing new conflicts -> move
            if _can_place(emp, slot):
                # remove from whoever currently has it
                for e2, lst in emp_taken.items():
                    if slot_id in lst:
                        lst.remove(slot_id); break
                emp_taken[emp].append(slot_id)
                return True
            # else try to free space on that emp by relocating its conflicting slots
            conflicts = [sid for sid in emp_taken[emp] if _overlap(slot, next_sl[sid])]
            if not conflicts:
                # nothing actually blocks; take it
                for e2, lst in emp_taken.items():
                    if slot_id in lst:
                        lst.remove(slot_id); break
                emp_taken[emp].append(slot_id)
                return True
            # lock this emp to avoid cycles while we try to move its conflicts
            new_locked = set(locked_emps); new_locked.add(emp)
            ok = True
            for sid in conflicts:
                if not dfs_relocate(sid, new_locked):
                    ok = False; break
            if ok:
                for e2, lst in emp_taken.items():
                    if slot_id in lst:
                        lst.remove(slot_id); break
                emp_taken[emp].append(slot_id)
                return True
        return False

    # Try to place each slot
    unmet = []
    for sl in slots:
        if not elig[sl["slot_id"]]:
            unmet.append({"task": sl["task"], "task_start_min": sl["s"], "task_end_min": sl["e"],
                          "needed": 1, "assigned": 0, "deficit": 1})
            continue
        if not dfs_place(sl["slot_id"], set()):
            unmet.append({"task": sl["task"], "task_start_min": sl["s"], "task_end_min": sl["e"],
                          "needed": 1, "assigned": 0, "deficit": 1})

    # Build report
    rows = []
    for emp, sids in emp_taken.items():
        # merge adjacent identical tasks if you like, but here each slot is one continuous task window
        for sid in sids:
            sl = next_sl[sid]
            rows.append({
                employee_col: emp,
                "task": sl["task"],
                "start_time": pd.to_datetime(sl["s"], unit="m", origin=origin_ts),
                "end_time":   pd.to_datetime(sl["e"], unit="m", origin=origin_ts),
            })
    report = (pd.DataFrame(rows) if rows else
              pd.DataFrame(columns=[employee_col,"task","start_time","end_time"]))
    report = report.sort_values([employee_col,"start_time","task"]).reset_index(drop=True)

    unmet_df = (pd.DataFrame(unmet) if unmet else
                pd.DataFrame(columns=["task","task_start_min","task_end_min","needed","assigned","deficit"]))

    if strict and not unmet_df.empty and int(unmet_df["deficit"].sum()) > 0:
        raise RuntimeError(f"Not enough coverage to assign whole tasks. "
                           f"Total unmet slots: {int(unmet_df['deficit'].sum())}")

    return report, unmet_df

# Retain the summary helper for reuse by main()
# --- PATCH: replace your current build_ot_summary(...) with this version ---

import pandas as pd
import numpy as np

def build_ot_summary(
    assignments: pd.DataFrame,
    shifts: pd.DataFrame,
    employee_pay_sum: pd.DataFrame | None,
    origin_ts,                       # pandas.Timestamp used as minute-zero origin
    employee_col: str = "EmployeeName",
    start_col: str = "StartDT",
    end_col: str = "EndDT",
    date_format: str = "%d/%m/%Y %H:%M",
) -> pd.DataFrame:
    """
    Build one row per employee with:
      EmployeeName | InitialStartDT | StartOTDT | OT_Early_Min | OT_Early_Min_Payable
                   | InitialEndDT   | EndOTDT   | OT_Late_Min  | OT_Late_Min_Payable | Min_Payable

    Definitions:
      - StartOTDT: earliest early-OT bucket start (converted to datetime) if any; else InitialStartDT.
      - EndOTDT  : latest late-OT bucket end (converted to datetime) if any; else InitialEndDT.
      - OT_Early_Min: max(0, InitialStartDT - StartOTDT) in minutes (continuous span).
      - OT_Late_Min : max(0, EndOTDT - InitialEndDT) in minutes (continuous span).

    Pay rule:
      - Each used window (early/late) has at least 60 minutes payable.
      - Final payable per window = max(continuous minutes, 60 if window used else 0).
      - Min_Payable = EarlyPayableFinal + LatePayableFinal.

    Notes:
      - If employee_pay_sum is provided (from the greedy), it can supply OT_Early_Min_Payable / OT_Late_Min_Payable.
        Otherwise we derive them as 60 when the window is used, 0 otherwise.
    """
    # 1) Base roster span per employee
    base = (shifts.groupby(employee_col, as_index=False)
                  .agg(InitialStartDT=(start_col, "min"),
                       InitialEndDT=(end_col, "max")))

    # 2) Earliest early start / latest late end from assignments (in minute offsets)
    if assignments is not None and len(assignments) > 0:
        df_early = assignments.loc[
            assignments["window_type"].astype(str).str.lower().eq("early"),
            [employee_col, "bucket_start_min"]
        ]
        df_late  = assignments.loc[
            assignments["window_type"].astype(str).str.lower().eq("late"),
            [employee_col, "bucket_end_min"]
        ]

        early_min = (df_early.groupby(employee_col, as_index=False)["bucket_start_min"]
                           .min()
                           .rename(columns={"bucket_start_min": "EarlyMinStartMin"}))
        late_max  = (df_late.groupby(employee_col, as_index=False)["bucket_end_min"]
                          .max()
                          .rename(columns={"bucket_end_min": "LateMaxEndMin"}))
    else:
        early_min = pd.DataFrame({employee_col: [], "EarlyMinStartMin": []})
        late_max  = pd.DataFrame({employee_col: [], "LateMaxEndMin":  []})

    out = (base.merge(early_min, on=employee_col, how="left")
                .merge(late_max,  on=employee_col, how="left"))

    # 3) Compute StartOTDT / EndOTDT as datetimes
    origin_ts = pd.to_datetime(origin_ts)
    out["StartOTDT"] = out["InitialStartDT"]
    has_early = out["EarlyMinStartMin"].notna()
    if has_early.any():
        out.loc[has_early, "StartOTDT"] = pd.to_datetime(
            out.loc[has_early, "EarlyMinStartMin"].astype(float),
            unit="m",
            origin=origin_ts
        )

    out["EndOTDT"] = out["InitialEndDT"]
    has_late = out["LateMaxEndMin"].notna()
    if has_late.any():
        out.loc[has_late, "EndOTDT"] = pd.to_datetime(
            out.loc[has_late, "LateMaxEndMin"].astype(float),
            unit="m",
            origin=origin_ts
        )

    # 4) Continuous minutes (REAL VALUE): difference between roster and OT bounds
    # Early: InitialStartDT - StartOTDT when StartOTDT < InitialStartDT
    init_start = pd.to_datetime(out["InitialStartDT"])
    start_ot   = pd.to_datetime(out["StartOTDT"])
    early_span = (init_start - start_ot).dt.total_seconds() / 60.0
    early_span = np.where(early_span > 0, early_span, 0).astype(int)

    # Late: EndOTDT - InitialEndDT when EndOTDT > InitialEndDT
    init_end = pd.to_datetime(out["InitialEndDT"])
    end_ot   = pd.to_datetime(out["EndOTDT"])
    late_span = (end_ot - init_end).dt.total_seconds() / 60.0
    late_span = np.where(late_span > 0, late_span, 0).astype(int)

    out["OT_Early_Min"] = early_span
    out["OT_Late_Min"]  = late_span

    # 5) Minimum payable per window & final payable = max(continuous, min-per-window)
    # Bring in payable mins if provided; otherwise derive 60 when window used (>0), else 0
    if employee_pay_sum is not None and len(employee_pay_sum) > 0:
        pay_cols = employee_pay_sum[[employee_col]].copy()
        if "EarlyPaidMin" in employee_pay_sum.columns:
            pay_cols["OT_Early_Min_Payable"] = employee_pay_sum["EarlyPaidMin"].astype(int)
        if "LatePaidMin" in employee_pay_sum.columns:
            pay_cols["OT_Late_Min_Payable"]  = employee_pay_sum["LatePaidMin"].astype(int)
        out = out.merge(pay_cols, on=employee_col, how="left")

    # If not present from merge, derive per policy
    if "OT_Early_Min_Payable" not in out.columns:
        out["OT_Early_Min_Payable"] = np.where(out["OT_Early_Min"] > 0, 60, 0).astype(int)
    else:
        out["OT_Early_Min_Payable"] = out["OT_Early_Min_Payable"].fillna(0).astype(int)

    if "OT_Late_Min_Payable" not in out.columns:
        out["OT_Late_Min_Payable"]  = np.where(out["OT_Late_Min"]  > 0, 60, 0).astype(int)
    else:
        out["OT_Late_Min_Payable"]  = out["OT_Late_Min_Payable"].fillna(0).astype(int)

    # Window-wise maxima, then sum
    early_pay_final = np.maximum(out["OT_Early_Min"].astype(int), out["OT_Early_Min_Payable"].astype(int))
    late_pay_final  = np.maximum(out["OT_Late_Min"].astype(int),  out["OT_Late_Min_Payable"].astype(int))
    out["Min_Payable"] = (early_pay_final + late_pay_final).astype(int)

    # 6) Formatting and final columns
    out_fmt = out.copy()
    for c in ["InitialStartDT", "StartOTDT", "InitialEndDT", "EndOTDT"]:
        out_fmt[c] = pd.to_datetime(out_fmt[c]).dt.strftime(date_format)

    out_fmt[[
        "OT_Early_Min", "OT_Early_Min_Payable", "OT_Late_Min", "OT_Late_Min_Payable", "Min_Payable"
    ]] = out_fmt[[
        "OT_Early_Min", "OT_Early_Min_Payable", "OT_Late_Min", "OT_Late_Min_Payable", "Min_Payable"
    ]].fillna(0).astype(int)

    cols = [
        employee_col,
        "InitialStartDT", "StartOTDT", "OT_Early_Min", "OT_Early_Min_Payable",
        "InitialEndDT",   "EndOTDT",   "OT_Late_Min",  "OT_Late_Min_Payable",
        "Min_Payable",
    ]
    return out_fmt[cols]


def build_greedy_bucket_report(
    buckets_min: np.ndarray,            # 1D array of bucket start minutes (checker.buckets)
    demand: np.ndarray,                 # per-bucket demand (checker.demand)
    base_supply: np.ndarray,            # per-bucket rostered headcount (checker.supply)
    ot_assignments: pd.DataFrame | None,# from greedy (checker.ot_assignments)
    bucket_size: int,                   # minutes per bucket (checker.config.bucket_size)
    origin_ts,                          # pd.Timestamp (checker.time_origin)
    employee_col: str = "EmployeeName",
) -> pd.DataFrame:
    """
    Per-bucket report combining demand, rostered supply, OT headcount, and new supply.

    Returns a DataFrame with:
      bucket_start_min, bucket_end_min, bucket_start_dt, bucket_end_dt,
      demand, rostered_supply, ot_headcount, new_supply, gap_no_ot, gap_after_ot,
      ot_employees (comma-separated names who worked OT in that bucket)
    """
    T = len(buckets_min)
    demand = np.asarray(demand, dtype=float)
    base_supply = np.asarray(base_supply, dtype=float)

    # --- compute OT headcount per bucket from assignments ---
    ot_used = np.zeros(T, dtype=float)
    names_by_bucket: list[list[str]] = [[] for _ in range(T)]

    if ot_assignments is not None and len(ot_assignments) > 0:
        # robust index mapping (avoid float equality issues)
        b0 = float(buckets_min[0])
        for _, r in ot_assignments.iterrows():
            # expected columns: bucket_start_min, bucket_end_min, EmployeeName
            bs = float(r["bucket_start_min"])
            i = int(round((bs - b0) / float(bucket_size)))
            if 0 <= i < T:
                ot_used[i] += 1.0
                names_by_bucket[i].append(str(r[employee_col]))

        # unique + sorted names per bucket
        names_by_bucket = [", ".join(sorted(set(nms))) for nms in names_by_bucket]
    else:
        names_by_bucket = [""] * T

    # --- assemble report ---
    new_supply = base_supply + ot_used
    gap_no_ot = np.maximum(0.0, demand - base_supply)
    gap_after_ot = np.maximum(0.0, demand - new_supply)

    df = pd.DataFrame({
        "bucket_start_min": buckets_min,
        "bucket_end_min":   buckets_min + bucket_size,
        "demand":           demand,
        "rostered_supply":  base_supply,
        "ot_headcount":     ot_used,
        "new_supply":       new_supply,
        "gap_no_ot":        gap_no_ot,
        "gap_after_ot":     gap_after_ot,
        "ot_employees":     names_by_bucket,
    })

    # nice datetimes
    df["bucket_start_dt"] = pd.to_datetime(df["bucket_start_min"], unit="m", origin=origin_ts)
    df["bucket_end_dt"]   = pd.to_datetime(df["bucket_end_min"],   unit="m", origin=origin_ts)

    # move datetime columns next to mins
    cols = ["bucket_start_min", "bucket_start_dt", "bucket_end_min", "bucket_end_dt",
            "demand", "rostered_supply", "ot_headcount", "new_supply",
            "gap_no_ot", "gap_after_ot", "ot_employees"]
    return df[cols]


def build_employee_task_report(
    assignments: pd.DataFrame,
    tasks_df: pd.DataFrame,          # e.g. checker.tasks
    buckets: np.ndarray,
    bucket_size: int,
    origin_ts,
    *,
    employee_col: str = "EmployeeName",
    task_name_col: str = "Task",            # display name
    task_start_min_col: str = "TaskStartMin",
    task_end_min_col: str = "TaskEndMin",
    task_required_col: str = "NrEmployees",
) -> pd.DataFrame:
    """
    Map greedy OT assignments to tasks while enforcing:
      - An employee cannot do two tasks in the same bucket (time interval).
    If duplicates exist per (employee, bucket), extras are treated as overflow.

    Returns: [EmployeeName, task, start_time, end_time]
    """
    if assignments is None or assignments.empty:
        return pd.DataFrame(columns=[employee_col, "task", "start_time", "end_time"])

    # --- Build bucket index and normalise times ---
    T = len(buckets)
    bucket_index = {float(buckets[t]): t for t in range(T)}
    asg = assignments.copy()
    asg["_t"] = asg["bucket_start_min"].map(bucket_index).astype(int)
    asg["start_time"] = pd.to_datetime(asg["bucket_start_min"], unit="m", origin=origin_ts)
    asg["end_time"]   = pd.to_datetime(asg["bucket_end_min"],   unit="m", origin=origin_ts)

    # --- Enforce uniqueness per (employee, bucket) ---
    # Keep the FIRST row per (employee, _t); extras become overflow (not assigned to tasks).
    keep_mask = ~asg.duplicated([employee_col, "_t"], keep="first")
    unique_asg = asg[keep_mask].copy()
    overflow_same_bucket = asg[~keep_mask].copy()
    overflow_same_bucket["task"] = "Unassigned / Overflow (duplicate in same interval)"

    # If no tasks table, return with overflow merged and aggregated
    if tasks_df is None or tasks_df.empty:
        report = pd.concat([unique_asg[[employee_col, "start_time", "end_time"]]
                               .assign(task="Unspecified task"),
                            overflow_same_bucket[[employee_col, "task", "start_time", "end_time"]]],
                           ignore_index=True)
        report = report.sort_values([employee_col, "start_time"])
        # Merge consecutive slices with same (employee, task) and no gaps
        gap = (report["start_time"] != report["end_time"].shift(1))
        change = (report[employee_col] != report[employee_col].shift(1)) | (report["task"] != report["task"].shift(1)) | gap
        report["_seg"] = change.cumsum()
        report = (report.groupby([employee_col, "task", "_seg"], as_index=False)
                        .agg(start_time=("start_time","min"), end_time=("end_time","max"))
                        .drop(columns="_seg")
                        .sort_values([employee_col, "start_time"]))
        return report[[employee_col, "task", "start_time", "end_time"]]

    # --- Prepare tasks activity per bucket ---
    tdf = tasks_df.copy()
    tdf[task_start_min_col] = tdf[task_start_min_col].astype(float)
    tdf[task_end_min_col]   = tdf[task_end_min_col].astype(float)
    tdf[task_required_col]  = tdf[task_required_col].astype(int)

    # Precompute tasks active in each bucket, prioritise by earlier start then task name
    active_by_t = [[] for _ in range(T)]
    for i, row in tdf.iterrows():
        t0 = max(0, int(np.searchsorted(buckets, row[task_start_min_col], side="right") - 1))
        for t in range(t0, T):
            b_start = float(buckets[t]); b_end = b_start + float(bucket_size)
            if b_start < row[task_end_min_col] and b_end > row[task_start_min_col]:
                active_by_t[t].append(int(i))
            if b_start >= row[task_end_min_col]:
                break
    tdf["_priority_key"] = list(zip(tdf[task_start_min_col], tdf[task_name_col].astype(str)))
    for t in range(T):
        active_by_t[t].sort(key=lambda idx: tdf.loc[idx, "_priority_key"])

    # --- Allocate one task per (employee, bucket) ---
    unique_asg["task_idx"] = -1
    for t, grp in unique_asg.groupby("_t", sort=False):
        if t < 0 or t >= T:
            continue
        task_list = active_by_t[t]
        if not task_list:
            continue
        need = {idx: int(tdf.loc[idx, task_required_col]) for idx in task_list}
        have = {idx: 0 for idx in task_list}
        # stable row order => stable assignment
        for ridx in grp.index:
            chosen = next((idx for idx in task_list if have[idx] < need[idx]), None)
            if chosen is None:
                # no remaining task capacity in this bucket
                overflow_same_bucket = pd.concat([
                    overflow_same_bucket,
                    unique_asg.loc[[ridx]].assign(task="Unassigned / Overflow (no task capacity)").loc[:, [employee_col,"task","start_time","end_time"]]
                ])
                continue
            unique_asg.at[ridx, "task_idx"] = chosen
            have[chosen] += 1

    # Label tasks
    def _task_label(i: int) -> str:
        if i == -1:
            return "Unassigned / Overflow"
        return str(tdf.loc[i, task_name_col])

    unique_asg["task"] = unique_asg["task_idx"].apply(_task_label)

    # --- Combine assigned + overflow, then merge consecutive slices ---
    assigned_part = unique_asg[[employee_col, "task", "start_time", "end_time"]]
    extra_part = overflow_same_bucket[[employee_col, "task", "start_time", "end_time"]]
    report = pd.concat([assigned_part, extra_part], ignore_index=True).sort_values([employee_col, "start_time"])

    # Merge consecutive slices for the same (employee, task) with no gaps
    gap = (report["start_time"] != report["end_time"].shift(1))
    change = (report[employee_col] != report[employee_col].shift(1)) | (report["task"] != report["task"].shift(1)) | gap
    report["_seg"] = change.cumsum()
    report = (report.groupby([employee_col, "task", "_seg"], as_index=False)
                    .agg(start_time=("start_time","min"), end_time=("end_time","max"))
                    .drop(columns="_seg")
                    .sort_values([employee_col, "start_time"]))

    return report[[employee_col, "task", "start_time", "end_time"]]


import pandas as pd
import numpy as np

def build_whole_task_assignments(
    shifts: pd.DataFrame,
    tasks_df: pd.DataFrame,
    buckets: np.ndarray,
    bucket_size: int,
    origin_ts,
    ot_assignments: pd.DataFrame | None = None,
    *,
    employee_col: str = "EmployeeName",
    shift_start_col: str = "ShiftStartMin",
    shift_end_col: str = "ShiftEndMin",
    task_name_col: str = "Task",
    task_start_min_col: str = "TaskStartMin",
    task_end_min_col: str = "TaskEndMin",
    task_required_col: str = "NrEmployees",
    strict: bool = True,   # raise if anything can’t be fully covered
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Assign WHOLE tasks to employees.
    An employee can only be assigned if they are continuously available for
    the full task window [TaskStartMin, TaskEndMin). Availability = union of
    rostered shift intervals and OT intervals (from greedy).
    Returns:
      assigned_report: columns [EmployeeName, task, start_time, end_time]
      unmet_df: rows for any task slots that could not be filled
    """
    if tasks_df is None or tasks_df.empty:
        return (pd.DataFrame(columns=[employee_col, "task", "start_time", "end_time"]),
                pd.DataFrame(columns=["task","task_start_min","task_end_min","needed","assigned","deficit"]))

    # --- Normalise inputs
    tasks = tasks_df.copy()
    tasks[task_start_min_col] = tasks[task_start_min_col].astype(float)
    tasks[task_end_min_col]   = tasks[task_end_min_col].astype(float)
    tasks[task_required_col]  = tasks[task_required_col].astype(int)

    sh = shifts.copy()
    sh[shift_start_col] = sh[shift_start_col].astype(float)
    sh[shift_end_col]   = sh[shift_end_col].astype(float)

    # --- Build availability per employee: union(shift, OT)
    from collections import defaultdict
    avail = defaultdict(list)  # emp -> [[s,e), ...]
    for _, r in sh.iterrows():
        s, e = float(r[shift_start_col]), float(r[shift_end_col])
        if e > s:
            avail[str(r[employee_col])].append([s, e])

    if ot_assignments is not None and len(ot_assignments) > 0:
        tmp = ot_assignments[[employee_col, "bucket_start_min", "bucket_end_min"]].dropna().copy()
        if not tmp.empty:
            tmp["bucket_start_min"] = tmp["bucket_start_min"].astype(float)
            tmp["bucket_end_min"]   = tmp["bucket_end_min"].astype(float)
            tmp.sort_values([employee_col, "bucket_start_min", "bucket_end_min"], inplace=True)
            for emp, grp in tmp.groupby(employee_col, sort=False):
                s = e = None
                for _, g in grp.iterrows():
                    cs, ce = float(g["bucket_start_min"]), float(g["bucket_end_min"])
                    if s is None:
                        s, e = cs, ce
                    elif abs(cs - e) < 1e-9 or cs <= e:  # contiguous/overlap
                        e = max(e, ce)
                    else:
                        if e > s:
                            avail[str(emp)].append([s, e])
                        s, e = cs, ce
                if e is not None and e > s:
                    avail[str(emp)].append([s, e])

    def _merge(iv):
        if not iv: return []
        iv = sorted(iv)
        out = [iv[0]]
        for s, e in iv[1:]:
            ps, pe = out[-1]
            if s <= pe + 1e-9:
                out[-1][1] = max(pe, e)
            else:
                out.append([s, e])
        return out

    for emp in list(avail.keys()):
        avail[emp] = _merge(avail[emp])

    # Busy intervals after we assign tasks (to avoid overlaps)
    busy = {emp: [] for emp in avail.keys()}
    def _conflicts(busy_list, s, e):
        for bs, be in busy_list:
            if not (e <= bs or s >= be):
                return True
        return False

    def _covers(iv_list, s, e):
        # True if any single availability interval fully contains [s,e)
        return any(a <= s + 1e-9 and b >= e - 1e-9 for a, b in iv_list)

    # Assign longer tasks first when they start at the same time
    tasks["_dur"] = (tasks[task_end_min_col] - tasks[task_start_min_col]).astype(float)
    tasks = tasks.sort_values([task_start_min_col, "_dur"], ascending=[True, False]).reset_index(drop=True)

    assigned_rows, unmet_rows = [], []
    load = {emp: 0.0 for emp in avail.keys()}  # minutes already committed

    for _, row in tasks.iterrows():
        tname = str(row[task_name_col])
        s, e = float(row[task_start_min_col]), float(row[task_end_min_col])
        need, got = int(row[task_required_col]), 0

        # Eligible employees: fully cover [s,e) and not already busy in that window
        candidates = []
        for emp, iv in avail.items():
            if _covers(iv, s, e) and not _conflicts(busy.get(emp, []), s, e):
                slack = min((b - a) - (e - s) for a, b in iv if a <= s + 1e-9 and b >= e - 1e-9)
                candidates.append((slack, load.get(emp, 0.0), emp))
        candidates.sort()  # least slack, then least load

        for _, _, emp in candidates[:need]:
            assigned_rows.append({
                employee_col: emp,
                "task": tname,
                "start_time": pd.to_datetime(s, unit="m", origin=origin_ts),
                "end_time":   pd.to_datetime(e, unit="m", origin=origin_ts),
            })
            busy.setdefault(emp, []).append([s, e])
            load[emp] = load.get(emp, 0.0) + (e - s)
            got += 1
            if got >= need:
                break

        if got < need:
            unmet_rows.append({
                "task": tname, "task_start_min": s, "task_end_min": e,
                "needed": need, "assigned": got, "deficit": need - got,
            })

    report = (pd.DataFrame(assigned_rows)
              if assigned_rows else pd.DataFrame(columns=[employee_col, "task", "start_time", "end_time"]))
    unmet_df = (pd.DataFrame(unmet_rows)
                if unmet_rows else pd.DataFrame(columns=["task","task_start_min","task_end_min","needed","assigned","deficit"]))

    if strict and not unmet_df.empty and int(unmet_df["deficit"].sum()) > 0:
        raise RuntimeError(f"Not enough coverage to assign whole tasks. "
                           f"Total unmet slots: {int(unmet_df['deficit'].sum())}")

    return report.sort_values([employee_col, "start_time", "task"]).reset_index(drop=True), unmet_df


# Utilities.py or Greedy_assigner.py
import numpy as np
import pandas as pd
from Utilities import build_ot_masks  # you already have this

def audit_whole_task_feasibility(
    shifts, tasks_df, buckets, bucket_size, ot_cap_min,
    employee_col="EmployeeName",
    shift_start_col="ShiftStartMin", shift_end_col="ShiftEndMin",
    task_name_col="Task", task_start_min_col="TaskStartMin",
    task_end_min_col="TaskEndMin", task_required_col="NrEmployees",
):
    """For each task slot, count candidate employees who could cover the entire window
       using roster + early (+late) OT within policy (masks + cap)."""
    sh = shifts[[employee_col, shift_start_col, shift_end_col]].copy()
    sh[shift_start_col] = sh[shift_start_col].astype(float)
    sh[shift_end_col]   = sh[shift_end_col].astype(float)
    T = len(buckets); b0 = float(buckets[0]); step = float(bucket_size)

    # allowed early/late per (emp, bucket)
    early_masks, late_masks = build_ot_masks(shifts, buckets, bucket_size)
    cap_buckets = int(ot_cap_min // bucket_size)

    rows = []
    for _, task in tasks_df.iterrows():
        s = float(task[task_start_min_col]); e = float(task[task_end_min_col])
        need = int(task[task_required_col])

        cand = 0
        for _, r in sh.iterrows():
            rs, re = float(r[shift_start_col]), float(r[shift_end_col])
            early_need = max(0.0, rs - s)
            late_need  = max(0.0, e - re)
            early_b = int(np.ceil(early_need / step))
            late_b  = int(np.ceil(late_need  / step))
            if early_b + late_b > cap_buckets:
                continue  # would exceed cap even if masks allow

            ok = True
            # Check masks have enough usable buckets in the needed regions
            if early_b > 0:
                # buckets strictly before rs that are early-eligible for this emp
                t_last_before = int(np.floor((rs - b0) / step)) - 1
                avail_early = sum(early_masks.loc[_ , :].values[0][max(0, t_last_before - early_b + 1):t_last_before+1]) \
                              if isinstance(early_masks, pd.DataFrame) else \
                              int(np.sum(early_masks[_ , max(0, t_last_before - early_b + 1):t_last_before+1]))
                if avail_early < early_b:
                    ok = False
            if ok and late_b > 0:
                t_first_after = int(np.ceil((re - b0) / step))
                avail_late = sum(late_masks.loc[_ , :].values[0][t_first_after:t_first_after + late_b]) \
                             if isinstance(late_masks, pd.DataFrame) else \
                             int(np.sum(late_masks[_ , t_first_after:t_first_after + late_b]))
                if avail_late < late_b:
                    ok = False
            if ok:
                cand += 1

        rows.append({
            "task": str(task[task_name_col]),
            "task_start_min": s, "task_end_min": e,
            "needed": need, "candidate_employees": cand,
            "feasible": cand >= need
        })

    audit = pd.DataFrame(rows).sort_values(["feasible","task_start_min","task"], ascending=[True, True, True])
    return audit


# Greedy_assigner.py
from collections import defaultdict
from Utilities import build_ot_masks

# Greedy_assigner.py
import numpy as np
import pandas as pd
from collections import defaultdict
from Utilities import build_ot_masks

def retarget_ot_for_whole_tasks(
    assignments: pd.DataFrame,
    shifts: pd.DataFrame,
    tasks_df: pd.DataFrame,
    buckets: np.ndarray,
    bucket_size: int,
    ot_cap_min: int,
    employee_col: str = "EmployeeName",
    shift_start_col: str = "ShiftStartMin",
    shift_end_col: str   = "ShiftEndMin",
    task_name_col: str   = "Task",
    task_start_col: str  = "TaskStartMin",
    task_end_col: str    = "TaskEndMin",
):
    """Reassign existing OT buckets to concentrate early/late OT on specific employees
       so they can cover whole tasks. Preserves per-bucket OT headcount."""
    if assignments is None or assignments.empty:
        return assignments

    asg = assignments.copy().reset_index(drop=True)
    sh  = shifts[[employee_col, shift_start_col, shift_end_col]].copy()
    sh[shift_start_col] = sh[shift_start_col].astype(float)
    sh[shift_end_col]   = sh[shift_end_col].astype(float)

    tasks = tasks_df[[task_name_col, task_start_col, task_end_col, "NrEmployees"]].copy()
    tasks[task_start_col] = tasks[task_start_col].astype(float)
    tasks[task_end_col]   = tasks[task_end_col].astype(float)
    tasks["NrEmployees"]  = tasks["NrEmployees"].astype(int)

    T = len(buckets); b0 = float(buckets[0]); step = float(bucket_size)
    cap_buckets = int(ot_cap_min // bucket_size)

    # OT masks per (employee, bucket)
    early_masks, late_masks = build_ot_masks(shifts, buckets, bucket_size)

    # Track bucket → list[assignment_row_index]
    rows_by_t = defaultdict(list)
    for i, r in asg.iterrows():
        t = int(round((float(r["bucket_start_min"]) - b0) / step))
        if 0 <= t < T:
            rows_by_t[t].append(i)

    # Track employee OT usage so we don't exceed the cap
    early_used = defaultdict(int); late_used = defaultdict(int)
    for _, r in asg.iterrows():
        side = str(r.get("window_type", "late")).lower()
        if side == "early":
            early_used[str(r[employee_col])] += 1
        else:
            late_used[str(r[employee_col])]  += 1

    # Helper: give `need_b` OT buckets on a side to `emp`, stealing from donor buckets nearest the boundary
    def grant(emp, side, boundary_min, need_b, emp_idx):
        gained = 0
        if side == "early":
            # search backwards from boundary
            t_end = int(round((boundary_min - b0) / step))
            cand = [(t_end - 1 - k) for k in range(200) if t_end - 1 - k >= 0]
            mask_row = early_masks[emp_idx]
        else:
            # search forwards from boundary
            t_start = int(round((boundary_min - b0) / step))
            cand = [(t_start + k) for k in range(200) if t_start + k < T]
            mask_row = late_masks[emp_idx]

        for t in cand:
            if not mask_row[t]:
                continue
            if not rows_by_t.get(t):
                continue
            # pick a donor row whose employee != emp
            ridx = next((ri for ri in rows_by_t[t] if asg.at[ri, employee_col] != emp), None)
            if ridx is None:
                continue
            # reassign
            asg.at[ridx, employee_col] = emp
            asg.at[ridx, "window_type"] = side
            gained += 1
            if side == "early": early_used[emp] += 1
            else:               late_used[emp]  += 1
            if gained >= need_b:
                break
        return gained

    # Sort tasks: earliest start, then longer first (helps pack)
    tasks = tasks.sort_values([task_start_col, task_end_col]).reset_index(drop=True)

    # Quick busy map per employee (to avoid giving same emp two overlapping whole tasks)
    busy = defaultdict(list)
    def overlaps(s, e, lst):
        return any(not (e <= bs or s >= be) for bs, be in lst)

    # Try to make each task holdable by some employees by concentrating OT on them
    for _, tk in tasks.iterrows():
        s = float(tk[task_start_col]); e = float(tk[task_end_col]); need = int(tk["NrEmployees"]); got = 0

        # Candidate employees: compute early/late buckets required relative to roster
        cands = []
        for idx, r in sh.reset_index(drop=True).iterrows():
            emp = str(r[employee_col]); rs, re = float(r[shift_start_col]), float(r[shift_end_col])
            eb = max(0, int(np.ceil(max(0.0, rs - s) / step)))
            lb = max(0, int(np.ceil(max(0.0, e - re) / step)))
            # cap check
            if early_used[emp] + eb + late_used[emp] + lb > cap_buckets:
                continue
            cands.append((eb + lb, max(eb, lb), emp, rs, re, eb, lb, idx))
        cands.sort()  # prefer fewer buckets, then more balanced

        for _, _, emp, rs, re, eb, lb, emp_idx in cands:
            if overlaps(s, e, busy[emp]):
                continue
            ok = True
            if eb > 0 and grant(emp, "early", rs, eb, emp_idx) < eb:
                ok = False
            if ok and lb > 0 and grant(emp, "late", re, lb, emp_idx) < lb:
                ok = False
            if ok:
                busy[emp].append([s, e])
                got += 1
            if got >= need:
                break
        # If we couldn't make it for this task, we just move on; the whole-task assigner will still report any remaining unmet.

    return asg

