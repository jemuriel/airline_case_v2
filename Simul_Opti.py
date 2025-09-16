
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px

import Utilities as util
from MIP_model import MIPScheduler, MIPConfig
from Run_main import MAIN_PATH

# -------------------------------
# Configuration
# -------------------------------

@dataclass(frozen=True)
class SimConfig:
    """High‑level simulation controls."""
    scenarios: int = 100
    pert_minutes: int = 10
    bucket_min: int = 5
    engine: str = "cbc"   # cbc|xpress|gurobi|...
    msg: bool = True


# -------------------------------
# Pure utility functions
# -------------------------------

from pathlib import Path
from typing import Dict
import pandas as pd
import numpy as np


def perturb_eta(
    pertur_minutes: int,
    rng: np.random.Generator,
    input_path: str | Path,
) -> Dict[str, pd.DataFrame]:
    """
    Return a modified workbook (as dict of DataFrames) with Turnaround.ETA jittered
    for ~10% of flights (rows where random > 0.9).
    The function is pure with respect to disk I/O (no writes).
    All other sheets are preserved and returned alongside the modified Turnaround sheet.
    """
    input_path = Path(fr'{input_path}\InternationalAirDataCorrected.xlsx')

    # Read ALL sheets as a dict[str, DataFrame]
    sheet_names = pd.ExcelFile(input_path).sheet_names
    data_dic: Dict[str, pd.DataFrame] = {
        sheet: pd.read_excel(input_path, sheet_name=sheet) for sheet in sheet_names
    }

    # Work on a copy of the relevant sheet
    turnaround_df = data_dic["Turnaround"].copy()

    # Ensure datetime dtype
    turnaround_df["ETA"] = pd.to_datetime(turnaround_df["ETA"], errors="coerce")

    # Generate random numbers per row
    n = len(turnaround_df)
    mask = rng.random(n) > 0.9  # ~10% of flights will be disturbed

    # Build shifts only for selected rows
    shift = rng.integers(-pertur_minutes, pertur_minutes + 1, size=n)
    turnaround_df.loc[mask, "ETA"] = (
        turnaround_df.loc[mask, "ETA"]
        + pd.to_timedelta(shift[mask], unit="m")
    )

    # Put it back into the dict and return
    data_dic["Turnaround"] = turnaround_df
    return data_dic


def _extract_metrics_from_ot_summary(
    ot_summary: Optional[pd.DataFrame],
) -> tuple[dict, pd.DataFrame]:
    """Compute aggregate OT metrics + per‑employee rows from build_ot_summary output.

    Returns (metrics_dict, per_employee_df) where per_employee_df has columns:
        ['EmployeeName', 'WorkedOTMin', 'PaidOTMin']
    """
    if ot_summary is None or ot_summary.empty:
        return {
            "total_worked_min": 0,
            "total_paid_min": 0,
            "n_employees": 0,
        }, pd.DataFrame(columns=["EmployeeName", "WorkedOTMin", "PaidOTMin"])

    df = ot_summary.copy()
    for c in [
        "OT_Early_Min",
        "OT_Late_Min",
        "OT_Early_Min_Payable",
        "OT_Late_Min_Payable",
        "Min_Payable",
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    worked = df.get("OT_Early_Min", 0) + df.get("OT_Late_Min", 0)
    if "OT_Early_Min_Payable" in df.columns and "OT_Late_Min_Payable" in df.columns:
        paid = df["OT_Early_Min_Payable"] + df["OT_Late_Min_Payable"]
    else:
        paid = df.get("Min_Payable", 0)

    metrics = {
        "total_worked_min": int(worked.sum()),
        "total_paid_min": int(pd.to_numeric(paid, errors="coerce").fillna(0).sum()),
        "n_employees": int(df.shape[0]),
    }
    per_emp = pd.DataFrame(
        {
            "EmployeeName": (
                df["EmployeeName"]
                if "EmployeeName" in df.columns
                else pd.Series(range(len(df))).astype(str)
            ),
            "WorkedOTMin": worked.astype(int),
            "PaidOTMin": pd.to_numeric(paid, errors="coerce").fillna(0).astype(int),
        }
    )
    return metrics, per_emp


# -------------------------------
# Orchestrator class
# -------------------------------

class SimOptRunner:
    def __init__(
        self,
        input_path: str | Path,
        cfg: SimConfig = SimConfig(),
        balance_hours: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.input_putputh_dir = Path(input_path)
        self.cfg = cfg
        self.rng = rng or np.random.default_rng()

        # Base capacity config for all scenarios (immutable dataclass)
        self.capacity_cfg = util.CapacityConfig(
            bucket_size=cfg.bucket_min,
            over_time=True,
            solver="mip",
            mip_engine=cfg.engine,
            balance_hours=balance_hours,
        )

    # ---------- Builders ----------
    def _build_scheduler(self, mod_data_file_dic: Optional[Dict[str, pd.DataFrame]] = None) -> MIPScheduler:
        """Factory for a fresh MIPScheduler per scenario."""
        return MIPScheduler(main_path=MAIN_PATH,config=self.capacity_cfg, cfg=MIPConfig(), mod_data_file_dic=mod_data_file_dic)

    # ---------- Single scenario ----------
    def run_one_scenario(self) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Perturb ETAs, solve the MIP, and return (ot, assignment, metrics) for one scenario."""
        mod_data = perturb_eta(self.cfg.pert_minutes, self.rng, self.input_putputh_dir)
        mip = self._build_scheduler(mod_data)

        mip.build()
        mip.solve(solver=None, msg=self.cfg.msg, engine=self.cfg.engine)

        ot = mip.ot_summary.copy() if getattr(mip, "ot_summary", None) is not None else pd.DataFrame()
        assign = (
            mip.assignment_report.copy() if getattr(mip, "assignment_report", None) is not None else pd.DataFrame()
        )

        # Aggregate metrics (robust to missing columns)
        worked = float(ot["TotalWorkedMin"].sum()) if "TotalWorkedMin" in ot else 0.0
        paid = float(ot["TotalPaidMin"].sum()) if "TotalPaidMin" in ot else 0.0
        early_paid = float(ot["EarlyPaidMin"].sum()) if "EarlyPaidMin" in ot else 0.0
        late_paid = float(ot["LatePaidMin"].sum()) if "LatePaidMin" in ot else 0.0
        n_emp = int(ot["EmployeeName"].nunique()) if "EmployeeName" in ot else 0

        metrics = {
            "status": getattr(mip, "status", None),
            "total_paid_min": paid,
            "total_worked_min": worked,
            "total_early_paid": early_paid,
            "total_late_paid": late_paid,
            "n_employees": n_emp,
        }
        return ot, assign, metrics

    # ---------- Batch (all scenarios) ----------
    def simulate(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Run self.cfg.scenarios scenarios and return (scenario_metrics, per_employee_ot)."""
        scen_rows: list[dict] = []
        ot_rows: list[pd.DataFrame] = []

        for s in range(self.cfg.scenarios):
            ot, assign, metrics = self.run_one_scenario()
            metrics["scenario_id"] = s + 1
            scen_rows.append(metrics)

            if not ot.empty:
                # Normalise to per‑employee Worked/Paid minutes (fallback if needed)
                _, per_emp = _extract_metrics_from_ot_summary(ot)
                tmp = per_emp.copy()
                tmp["scenario_id"] = s + 1
                ot_rows.append(tmp)

        scenario_metrics = pd.DataFrame(scen_rows)
        per_emp_cols = ["EmployeeName", "WorkedOTMin", "PaidOTMin", "scenario_id"]
        ot_minutes_all = (
            pd.concat(ot_rows, ignore_index=True)[per_emp_cols]
            if ot_rows
            else pd.DataFrame(columns=per_emp_cols)
        )
        return scenario_metrics, ot_minutes_all

    # ---------- Outputs ----------
    def save_csv(self, scenario_metrics: pd.DataFrame, ot_minutes_all: pd.DataFrame) -> None:
        """Save CSVs into output_dir, creating it if needed. Does nothing if output_dir is None."""
        if self.input_putputh_dir is None:
            return
        self.input_putputh_dir.mkdir(parents=True, exist_ok=True)
        (self.input_putputh_dir / "sim_scenario_metrics.csv").write_text(
            scenario_metrics.to_csv(index=False)
        )
        (self.input_putputh_dir / "sim_employee_ot_minutes.csv").write_text(
            ot_minutes_all.to_csv(index=False)
        )

    def plot_charts(self, scenario_metrics: pd.DataFrame, ot_minutes_all: pd.DataFrame) -> None:
        """Interactive Plotly charts: OT distribution and status percentages."""
        # Pooled per‑scenario totals (Worked/Paid) — choose Paid by default
        if not ot_minutes_all.empty:
            grouped = ot_minutes_all.groupby("scenario_id", as_index=False).sum(numeric_only=True)
            y_col = "PaidOTMin" if "PaidOTMin" in grouped.columns else "WorkedOTMin"
            fig1 = px.histogram(
                grouped,
                x=y_col,
                labels={y_col: "Overtime minutes per employee (pooled across scenarios)", "count": "Frequency"},
                title="Distribution of Total Overtime (Pooled)",
            )
            fig1.update_layout(bargap=0.05, width=900, height=500)
            fig1.show()

        if not scenario_metrics.empty and "status" in scenario_metrics.columns:
            counts = (
                scenario_metrics["status"].value_counts(normalize=True).rename_axis("status").reset_index(name="pct")
            )
            counts["pct"] = counts["pct"] * 100
            fig2 = px.bar(
                counts,
                x="status",
                y="pct",
                text=counts["pct"].map(lambda v: f"{v:.1f}%"),
                title="Scenario Status Distribution (%)",
                labels={"status": "Scenario Status", "pct": "Percentage of Scenarios"},
            )
            fig2.update_traces(textposition="outside")
            fig2.update_layout(yaxis=dict(range=[0, 100]), width=700, height=400)
            fig2.show()


# -------------------------------
# CLI
# -------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run simulation–optimisation over ETA‑perturbed scenarios.")
    p.add_argument("--scenarios", type=int, default=5, help="Number of scenarios to run")
    p.add_argument("--pmin", type=int, default=20, help="± minutes perturbation of ETA")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--bucket-min", type=int, default=5, help="Bucket size in minutes")
    p.add_argument("--engine", type=str, default="xpress", help="MIP engine, e.g., cbc|xpress|gurobi|…")
    p.add_argument("--no-plots", action="store_true", help="Skip plotting (still writes CSVs)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)

    cfg = SimConfig(
        scenarios=int(args.scenarios),
        pert_minutes=int(args.pmin),
        bucket_min=int(args.bucket_min),
        engine=str(args.engine),
        msg=True,
    )

    rng = np.random.default_rng(int(args.seed))

    runner = SimOptRunner(
        input_path=MAIN_PATH,
        cfg=cfg,
        rng=rng,
    )

    scenario_metrics, ot_minutes_all = runner.simulate()
    runner.save_csv(scenario_metrics, ot_minutes_all)

    if not args.no_plots:
        runner.plot_charts(scenario_metrics, ot_minutes_all)


if __name__ == "__main__":
    main()
