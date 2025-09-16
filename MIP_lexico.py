# MIP_model.py  — drop-in replacement
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import pulp as pl

import Utilities as util
from Greedy_assigner import build_ot_summary


@dataclass(frozen=True)
class MIPConfigLexico:
    # Keep knobs here if you want to expose them on the CLI later
    overtime_rate_per_min: float = 1.0
    max_ext_min: int = 120  # max worked early+late
    big_m: int = 10_000  # horizon-scale big-M
    hierarchy_tolerance: float = 1e-6


class MIPSchedulerLexico:
    """
    Mirrors the pattern used by CapacityChecker:
    - pulls data via Utilities
    - computes time origin and task table via Utilities
    - builds/solves the MIP
    - exposes attributes so Charts.plot_gantt(checker_like) works
    """

    def __init__(self, main_path:str, config: util.CapacityConfig, cfg: Optional[MIPConfigLexico] = None):
        self.cfg = cfg or MIPConfigLexico()

        # --- Load canonical data from Utilities (keeps project-wide conventions)
        self.air_data_dic = util.create_dfs(initial_path=main_path)
        self.shifts = self.air_data_dic["Shift"].copy()
        self.turnarounds = self.air_data_dic["Turnaround"].copy()

        # Time origin & canonical task reference (same as CapacityChecker)
        self.time_origin = util.compute_time_origin(self.shifts, self.turnarounds)
        self.tasks = util.create_task_reference_table(self.air_data_dic, self.time_origin)

        # Shift minutes since origin (same fields used elsewhere)
        self.shifts["ShiftStartMin"] = util.minutes_since_origin(self.time_origin, self.shifts["StartDT"])
        self.shifts["ShiftEndMin"] = util.minutes_since_origin(self.time_origin, self.shifts["EndDT"])

        self.buckets = util.build_timeline_buckets(self.tasks, self.shifts, config.bucket_size)

        # Flags (default to False/0 if missing)
        if "EarlyStartPossible" not in self.shifts.columns:
            self.shifts["EarlyStartPossible"] = False
        if "LateFinishPossible" not in self.shifts.columns:
            self.shifts["LateFinishPossible"] = False

        # Model containers
        self.model: Optional[pl.LpProblem] = None
        self._vars = SimpleNamespace()  # will hold pulp vars dicts

        # Results
        self.status: Optional[str] = None
        self.employee_solution: Optional[pd.DataFrame] = None
        self.ot_summary: Optional[pd.DataFrame] = None

        # Minimal OT “assignments” (for Charts.plot_gantt) constructed post-solve
        self.ot_assignments: Optional[
            pd.DataFrame] = None  # columns: EmployeeName, bucket_start_min, bucket_end_min, window_type, minutes

    def _travel_minutes(self) -> Dict[Tuple[int, int], int]:
        trave_matrix = self.air_data_dic["TravelTime"]
        # tolerant picks
        col_from = 'GateFrom'
        col_to = 'GateTo'
        col_min = "Minutes"
        travel_time_dic = {}
        for _, row in trave_matrix.iterrows():
            gate_1, gate_2, min = int(row[col_from]), int(row[col_to]), int(row[col_min])
            travel_time_dic[(gate_1, gate_2)] = min
        return travel_time_dic

    def _gate_col(self) -> str:
        # Utilities keeps Turnaround’s original column names; Gate is typically "Gate"
        for c in ["Gate", "GATE"]:
            if c in self.tasks.columns:
                return c
        raise ValueError("Gate column not found in tasks; expected 'Gate'.")

    # ------------- model build -------------
    def build(self) -> None:
        mip_config = self.cfg
        BIG_M = mip_config.big_m

        # Canonical task fields from Utilities
        # TaskStartMin/TaskEndMin already integer minutes
        tasks = self.tasks.reset_index(drop=True).copy()
        tasks["TASK_ID"] = tasks.index.astype(int).astype(str)
        task_ids: List[str] = tasks["TASK_ID"].tolist()

        TASK_START = tasks.set_index("TASK_ID")["TaskStartMin"].astype(int).to_dict()
        TASK_END = tasks.set_index("TASK_ID")["TaskEndMin"].astype(int).to_dict()
        DURATION = tasks.set_index("TASK_ID")["Duration"].astype(int).to_dict()
        REQ_EMP = tasks.set_index("TASK_ID")["NrEmployees"].astype(int).to_dict()
        GATE = tasks.set_index("TASK_ID")[self._gate_col()].astype(int).to_dict()

        travel_dic = self._travel_minutes()

        def travel(g1, g2) -> int:
            if (g1, g2) in travel_dic:
                return travel_dic[(g1, g2)]
            if (g2, g1) in travel_dic:
                return travel_dic[(g2, g1)]
            return 0

        # Employees / roster windows
        emp_col = "EmployeeName"
        EMPLOYEES = self.shifts[emp_col].astype(str).tolist()
        EMP_START = dict(zip(self.shifts[emp_col].astype(str), self.shifts["ShiftStartMin"].astype(int)))
        EMP_END = dict(zip(self.shifts[emp_col].astype(str), self.shifts["ShiftEndMin"].astype(int)))
        CAN_EARLY = dict(zip(self.shifts[emp_col].astype(str), self.shifts["EarlyStartPossible"].astype(int)))
        CAN_LATE = dict(zip(self.shifts[emp_col].astype(str), self.shifts["LateFinishPossible"].astype(int)))

        # Build feasible arcs between tasks - time_space arcs
        tasks_arcs_ij: List[Tuple[str, str]] = []
        for i in task_ids:
            for j in task_ids:
                if i == j:
                    continue
                if TASK_START[j] >= TASK_END[i] + travel(int(GATE[i]), int(GATE[j])):
                    tasks_arcs_ij.append((i, j))

        # Build employee-tasks arcs
        lo_start_task_arcs = {emp: [] for emp in EMPLOYEES}
        hi_end_task_arcs = {emp: [] for emp in EMPLOYEES}
        for emp in EMPLOYEES:
            # start window
            low_start = EMP_START[emp] - (mip_config.max_ext_min if CAN_EARLY[emp] else 0)
            for i in task_ids:
                if TASK_START[i] >= low_start:
                    lo_start_task_arcs[emp].append(i)
            # end window
            hi_end = EMP_END[emp] + (mip_config.max_ext_min if CAN_LATE[emp] else 0)
            for i in task_ids:
                if TASK_END[i] <= hi_end:
                    hi_end_task_arcs[emp].append(i)

        # VARIABLES -----------------------------------------------------------------------------------
        m = pl.LpProblem("CrewScheduling_MIP_DAG", pl.LpMinimize)

        # Employee e traverse arc from low_start to task t
        x_emp_lo_task = {(e, i): pl.LpVariable(f"x_emp_lo_task[{e},{i}]", 0, 1, pl.LpBinary)
                         for e in EMPLOYEES for i in lo_start_task_arcs[e]}

        # Employee e traverse arc from task i to task j
        x_emp_tasks_task = {(e, i, j): pl.LpVariable(f"x_emp_tasks_task[{e},{i},{j}]", 0, 1, pl.LpBinary)
                   for e in EMPLOYEES for (i, j) in tasks_arcs_ij}

        # Employee e traverse arc from task i to hi_end
        x_emp_task_hi = {(e, i): pl.LpVariable(f"x_emp_task_hi[{e},{i}]", 0, 1, pl.LpBinary)
                         for e in EMPLOYEES for i in hi_end_task_arcs[e]}

        # Employee e traverse arc from low_start to hi_end
        x_emp_lo_hi = {e: pl.LpVariable(f"x_emp_lo_hi[{e}]", 0, 1, pl.LpBinary)
                        for e in EMPLOYEES}

        # Employee e serves task i
        z = {(e, i): pl.LpVariable(f"z[{e},{i}]", 0, 1, pl.LpBinary)
                        for e in EMPLOYEES for i in task_ids}

        # Employee e is used
        u_used = {e: pl.LpVariable(f"u_used[{e}]", 0, 1, pl.LpBinary)
                        for e in EMPLOYEES}

        # Start/end time at special tasks (start and end of shifts)
        lo_start = {e: pl.LpVariable(f"lo_start[{e}]", 0, BIG_M, pl.LpInteger)
                        for e in EMPLOYEES}

        hi_end = {e: pl.LpVariable(f"hi_end[{e}]", 0, BIG_M, pl.LpInteger)
                        for e in EMPLOYEES}

        # Overtime worked early/late
        ot_early = {e: pl.LpVariable(f"ot_early[{e}]", lowBound=0) for e in EMPLOYEES}
        ot_late = {e: pl.LpVariable(f"ot_late[{e}]", lowBound=0) for e in EMPLOYEES}

        # Fix charge activators - 60 min minimum
        fix_early = {e: pl.LpVariable(f"fix_early[{e}]", 0, 1, pl.LpBinary) for e in EMPLOYEES}
        fix_late = {e: pl.LpVariable(f"fix_late[{e}]", 0, 1, pl.LpBinary) for e in EMPLOYEES}

        # Actual min payable
        penalty_early = {e: pl.LpVariable(f"penalty_early[{e}]", lowBound=0) for e in EMPLOYEES}
        penalty_late = {e: pl.LpVariable(f"penalty_late[{e}]", lowBound=0) for e in EMPLOYEES}

        # Real working minutes per employee
        W = {emp: pl.LpVariable(f"W[{emp}]", lowBound=0) for emp in EMPLOYEES}

        # max and min bounds
        W_max = pl.LpVariable("W_max", lowBound=0)
        W_min = pl.LpVariable("W_min", lowBound=0)

        # CONSTRAINTS ----------------------------------------------------------------------
        # (1) Start exactly once from lo_start and end exactly once at hi_end
        for emp in EMPLOYEES:
            m += pl.lpSum(x_emp_lo_task.get((emp, i), 0) for i in lo_start_task_arcs[emp]) + x_emp_lo_hi[emp] == 1
            m += pl.lpSum(x_emp_task_hi.get((emp, i), 0) for i in hi_end_task_arcs[emp]) + x_emp_lo_hi[emp] == 1

        # (2) Flow conservation
        for emp in EMPLOYEES:
            for i in task_ids:
                inflow = pl.lpSum(x_emp_lo_task.get((emp, i), 0)) + pl.lpSum(
                    x_emp_tasks_task.get((emp, j, i), 0) for (j, _i) in tasks_arcs_ij if _i == i)
                outflow = pl.lpSum(x_emp_task_hi.get((emp, i), 0)) + pl.lpSum(
                    x_emp_tasks_task.get((emp, i, j), 0) for (_i, j) in tasks_arcs_ij if _i == i)
                m += inflow == z[(emp, i)]
                m += outflow == z[(emp, i)]

        # (3) Coverage
        for i in task_ids:
            m += pl.lpSum(z[(e, i)] for e in EMPLOYEES) == int(REQ_EMP[i])

        # (4) employee used
        for emp in EMPLOYEES:
            m += u_used[emp] == pl.lpSum(x_emp_lo_task.get((emp, i), 0) for i in lo_start_task_arcs[emp])

        # (5) start/end windows
        for emp in EMPLOYEES:
            be, ae = EMP_START[emp], EMP_END[emp]
            m += lo_start[emp] >= be - self.cfg.max_ext_min * CAN_EARLY[emp] * u_used[emp]
            m += lo_start[emp] <= be
            m += hi_end[emp] >= ae
            m += hi_end[emp] <= ae + self.cfg.max_ext_min * CAN_LATE[emp] * u_used[emp]

        # (6) link first/last tasks
        for emp in EMPLOYEES:
            for i in lo_start_task_arcs[emp]:
                m += lo_start[emp] <= TASK_START[i] + BIG_M * (1 - x_emp_lo_task[(emp, i)])
            for i in hi_end_task_arcs[emp]:
                m += hi_end[emp] >= TASK_END[i] - BIG_M * (1 - x_emp_task_hi[(emp, i)])

        # (7) early/late worked and cap
        for emp in EMPLOYEES:
            m += ot_early[emp] >= EMP_START[emp] - lo_start[emp]
            m += ot_late[emp] >= hi_end[emp] - EMP_END[emp]
            m += ot_early[emp] + ot_late[emp] <= self.cfg.max_ext_min * u_used[emp]
            if CAN_EARLY[emp] == 0:
                m += ot_early[emp] == 0
            if CAN_LATE[emp] == 0:
                m += ot_late[emp] == 0

        # (8) 60-min minimum payable (per used window)
        for emp in EMPLOYEES:
            m += ot_early[emp] <= self.cfg.max_ext_min * fix_early[emp]
            m += ot_late[emp] <= self.cfg.max_ext_min * fix_late[emp]
            m += penalty_early[emp] >= ot_early[emp]
            m += penalty_early[emp] >= 60 * fix_early[emp]
            m += penalty_late[emp] >= ot_late[emp]
            m += penalty_late[emp] >= 60 * fix_late[emp]
            # upper tightening bound
            m += penalty_early[emp] <= ot_early[emp] + 60 * fix_early[emp]
            m += penalty_late[emp] <= ot_late[emp] + 60 * fix_late[emp]

        # (9) real working minutes from assigned tasks
        for emp in EMPLOYEES:
            m += W[emp] == pl.lpSum(DURATION[i] * z[(emp, i)] for i in task_ids)

        # (10) range bounds
        for emp in EMPLOYEES:
            m += W_max >= W[emp]
            m += W_min <= W[emp]

        # objective ------------------------------------------------------------------------------
        primary_obj = pl.lpSum(self.cfg.overtime_rate_per_min * (penalty_early[emp] + penalty_late[emp])
                               for emp in EMPLOYEES)
        m += primary_obj

        # store
        self.model = m
        self._vars = SimpleNamespace(
            x_ui=x_emp_lo_task, x_ij=x_emp_tasks_task, x_iv=x_emp_task_hi, x_uv=x_emp_lo_hi, z=z,
            u_used=u_used, s_start=lo_start, s_end=hi_end,
            alpha=ot_early, beta=ot_late, f_early=fix_early, f_late=fix_late, p_early=penalty_early, p_late=penalty_late,
            # keep copies of sets for postprocessing
            T_ids=task_ids, EES=EMPLOYEES, S=TASK_START, E=TASK_END, B=EMP_START, A=EMP_END, REQ=REQ_EMP,
            emp_col=emp_col,
            DUR=DURATION,
            W=W, W_max=W_max, W_min=W_min,
            primary_obj=primary_obj,
        )

    # ------------- solve -------------
    def solve(self, solver=None, msg=True, engine: str | None = None, time_limit: int | None = None,
              threads: int | None = None):
        if self.model is None:
            self.build()
        if solver is None:
            solver = util.make_pulp_solver(engine or "cbc", msg=msg, time_limit=time_limit, threads=threads)
        self.model.solve(solver)
        self.status = pl.LpStatus[self.model.status]
        self._postprocess_solution()

    def solve_min_employees(self, solver=None, msg=True, engine: str | None = None,
                            time_limit: int | None = None, threads: int | None = None):
        """
        Single-objective solve: minimise headcount used (sum of u_used).
        All existing constraints (coverage, shift windows, OT <= 120, etc.) remain active.
        """

        if self.model is None:
            self.build()
        if solver is None:
            solver = util.make_pulp_solver(engine or "cbc", msg=msg, time_limit=time_limit, threads=threads)

        # Override the objective to headcount
        v = self._vars  # expects v.u_used and v.EES to exist
        self.model.sense = pl.LpMinimize
        self.model.setObjective(pl.lpSum(v.u_used[e] for e in v.EES))

        # Solve
        self.model.solve(solver)
        self.status = pl.LpStatus[self.model.status]

        # Usual post-processing/report generation
        self._postprocess_solution()

    def solve_hierarchical(self, solver=None, msg=True, engine: str | None = None,
                           time_limit: int | None = None, threads: int | None = None):
        """
        1) Solve with primary objective (OT payable) to optimality.
        2) Fix that objective value (within tolerance).
        3) Re-optimise with secondary objective: minimise W_max - W_min.
        """
        if self.model is None:
            self.build()
        if solver is None:
            solver = util.make_pulp_solver(engine or "cbc", msg=msg, time_limit=time_limit, threads=threads)

        # -------- Stage 1: primary objective
        self.model.solve(solver)
        self.status = pl.LpStatus[self.model.status]
        if self.status not in {"Optimal", "Feasible"}:
            self._postprocess_solution()
            return

        v = self._vars
        tol = self.cfg.hierarchy_tolerance
        z_star = float(pl.value(v.primary_obj))

        # -------- Stage 2: add optimality lock & change objective
        # Remove old objective
        # Add equality band around z_star
        self.model += (v.primary_obj <= z_star + tol)
        self.model += (v.primary_obj >= z_star - tol)

        # New objective: minimise workload range
        self.model.sense = pl.LpMinimize
        self.model.setObjective(v.W_max - v.W_min)

        # Re-solve
        self.model.solve(solver)
        self.status = pl.LpStatus[self.model.status]
        self._postprocess_solution()

    # ------------- results postproc -------------------------------------------------------------
    def _postprocess_solution(self) -> None:
        v = self._vars
        if self.status not in {"Optimal", "Feasible"}:
            self.employee_solution = pd.DataFrame()
            self.ot_assignments = pd.DataFrame()
            self.ot_summary = pd.DataFrame()
            return

        rows = []
        assign_rows = []
        for e in v.EES:
            used = pl.value(v.u_used[e]) > 0.5
            if not used:
                # still report zeros for completeness
                rows.append({
                    "EmployeeName": e,
                    "StartMin": v.B[e],
                    "EndMin": v.A[e],
                    "EarlyWorkedMin": 0,
                    "LateWorkedMin": 0,
                    "EarlyPaidMin": 0,
                    "LatePaidMin": 0,
                })
                continue

            s0 = int(round(pl.value(v.s_start[e])))
            s1 = int(round(pl.value(v.s_end[e])))
            a = float(pl.value(v.alpha[e]) or 0.0)
            b = float(pl.value(v.beta[e]) or 0.0)
            p_e = float(pl.value(v.p_early[e]) or 0.0)
            p_l = float(pl.value(v.p_late[e]) or 0.0)

            rows.append({
                "EmployeeName": e,
                "StartMin": s0,
                "EndMin": s1,
                "EarlyWorkedMin": int(round(a)),
                "LateWorkedMin": int(round(b)),
                "EarlyPaidMin": int(round(p_e)),
                "LatePaidMin": int(round(p_l)),
            })

            # Build a minimal “assignment” frame so Charts.plot_gantt can draw OT
            if a > 0:
                # early block from (B[e] - a) to B[e]
                assign_rows.append({
                    "EmployeeName": e,
                    "bucket_start_min": float(v.B[e] - int(round(a))),
                    "bucket_end_min": float(v.B[e]),
                    "minutes": int(round(a)),
                    "window_type": "early",
                    "marginal_paid_min": 0,  # not needed for chart
                })
            if b > 0:
                # late block from A[e] to (A[e] + b)
                assign_rows.append({
                    "EmployeeName": e,
                    "bucket_start_min": float(v.A[e]),
                    "bucket_end_min": float(v.A[e] + int(round(b))),
                    "minutes": int(round(b)),
                    "window_type": "late",
                    "marginal_paid_min": 0,
                })

        self.employee_solution = pd.DataFrame(rows)

        # conform to Greedy_assigner-style summaries so downstream code stays the same
        pay_sum = self.employee_solution.rename(columns={
            "EarlyWorkedMin": "EarlyWorkedMin",
            "LateWorkedMin": "LateWorkedMin",
            "EarlyPaidMin": "EarlyPaidMin",
            "LatePaidMin": "LatePaidMin",
        })[["EmployeeName", "EarlyWorkedMin", "LateWorkedMin", "EarlyPaidMin", "LatePaidMin"]].copy()
        pay_sum["TotalWorkedMin"] = pay_sum["EarlyWorkedMin"] + pay_sum["LateWorkedMin"]
        pay_sum["TotalPaidMin"] = pay_sum["EarlyPaidMin"] + pay_sum["LatePaidMin"]

        # Build OT summary table with Utilities helper (works even if assignments is empty,
        # but we pass our synthetic early/late blocks so StartOTDT/EndOTDT reflect the MIP)
        self.ot_assignments = pd.DataFrame(assign_rows, columns=[
            "EmployeeName", "bucket_start_min", "bucket_end_min", "minutes", "window_type", "marginal_paid_min"
        ])
        self.ot_summary = build_ot_summary(
            assignments=self.ot_assignments,
            shifts=self.shifts,
            employee_pay_sum=pay_sum,
            origin_ts=self.time_origin,
            employee_col="EmployeeName",
            start_col="StartDT",
            end_col="EndDT",
        )

        self.assignment_report = self.build_task_assignment_report()

    # ------------- adapter for Charts.plot_gantt -------------
    def as_checker_like(self) -> SimpleNamespace:
        """
        Returns a tiny object with the attributes Charts.plot_gantt expects:
          - time_origin, shifts, tasks, ot_assignments
        """
        return SimpleNamespace(
            time_origin=self.time_origin,
            shifts=self.shifts,
            tasks=self.tasks,
            ot_assignments=(self.ot_assignments if self.ot_assignments is not None else pd.DataFrame()),
            buckets=self.buckets,
        )

    def build_task_assignment_report(self, date_format: str = "%d/%m/%Y %H:%M") -> pd.DataFrame:
        """
        Returns one row per (Task, Employee) where z[e,i] = 1.
        Columns: ['TaskID','Task','EmployeeName','StartDT','EndDT','Gate','NrEmployees']
        """
        import pulp as pl
        if self.model is None or self.status not in {"Optimal", "Feasible"}:
            return pd.DataFrame()

        v = self._vars
        tasks = self.tasks.copy()

        # make a compact task index
        tasks = tasks.reset_index(drop=True).copy()
        tasks["TASK_ID"] = tasks.index.astype(int).astype(str)

        # Select useful task fields (Utilities creates these)  ⟶  Gate, TaskStartMin, TaskEndMin, NrEmployees, Task
        keep_cols = [c for c in ["TASK_ID", "Task", "TaskStartMin", "TaskEndMin", "NrEmployees", "Gate"] if
                     c in tasks.columns]
        tmeta = tasks[keep_cols].set_index("TASK_ID")

        rows = []
        for i in v.T_ids:
            for e in v.EES:
                val = pl.value(v.z[(e, i)])
                if val is not None and val > 0.5:
                    r = tmeta.loc[i]
                    sdt = self.time_origin + pd.to_timedelta(float(r["TaskStartMin"]), unit="m")
                    edt = self.time_origin + pd.to_timedelta(float(r["TaskEndMin"]), unit="m")
                    rows.append({
                        "TaskID": i,
                        "Task": str(r.get("Task", i)),
                        "EmployeeName": e,
                        "StartDT": sdt.strftime(date_format),
                        "EndDT": edt.strftime(date_format),
                        "Gate": int(r.get("Gate")) if pd.notna(r.get("Gate", np.nan)) else None,
                        "NrEmployees": int(r.get("NrEmployees")) if pd.notna(r.get("NrEmployees", np.nan)) else None,
                    })

        df = pd.DataFrame(rows, columns=["TaskID", "Task", "EmployeeName", "StartDT", "EndDT", "Gate", "NrEmployees"])
        df = df.sort_values(["StartDT", "TaskID", "EmployeeName"]).reset_index(drop=True)
        return df
