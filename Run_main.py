import sys

import Charts
import Utilities as util
from Capacity_check import CapacityChecker
import plotly.io as pio

from Greedy_assigner import GreedyAssigner, build_ot_summary, build_employee_task_report, build_greedy_bucket_report, \
    build_whole_task_assignments, audit_whole_task_feasibility, retarget_ot_for_whole_tasks, \
    assign_whole_tasks_with_reassignment
from MIP_lexico import MIPSchedulerLexico, MIPConfigLexico
from MIP_model import MIPScheduler, MIPConfig


# ------------------------------------ HOW TO RUN THE MODELS ----------------------------------------------------
# Change the path for input/putput - Ensure the file 'InternationalAirDataCorrected.xlsx is in folder
MAIN_PATH = r"D:\RTIO_case_study_2"

# Run from terminal ----------------------------------------------------------
# To run the single mip minimising the overtime penalties:
# python Run_main.py --solver mip --mip-engine xpress
# python Run_main.py --solver mip --mip-engine xpress --min-employees

# To run the lexicographic model minimising penalties + work balance
# python Run_main.py --solver mip --mip-engine xpress --balance-hours

# To run the simulation-optimisation model
# python Simul_Opti.py --scenarios 1000 --engine xpress --pmin 15

def main(argv=None):
    config = util.parse_args(argv if argv is not None else sys.argv[1:])
    solver = (getattr(config, "solver", None) or "mip").strip().lower()
    engine = (getattr(config, "mip_engine", None) or "xpress").strip().lower()

    capacity_checker = CapacityChecker(file_path=MAIN_PATH, config=config)
    fig = Charts.plot_capacity_curve(capacity_checker, config.bucket_size)
    fig.show()

    # --- MIP path (single entry point) ---
    mip_cfg = MIPConfigLexico()
    mip = MIPSchedulerLexico(main_path=MAIN_PATH,config=config, cfg=mip_cfg)

    if bool(getattr(config, "balance_hours", False)) and hasattr(mip, "solve_hierarchical"):
        mip.solve_hierarchical(
            solver=None,
            msg=True,
            engine=engine,
        )
        assign_path = fr"{MAIN_PATH}\mip_task_assignments_lexico.csv"
        shifts_path = fr"{MAIN_PATH}\mip_ot_assignments_lexico.csv"
    elif bool(getattr(config, "min_employees", False)) and hasattr(mip, "solve_min_employees"):
        mip.solve_min_employees(
            solver=None,
            msg=True,
            engine=engine,
        )
        assign_path = fr"{MAIN_PATH}\mip_task_employees.csv"
        shifts_path = fr"{MAIN_PATH}\mip_ot_assignments_employees.csv"
    else:
        mip.solve(
            solver=None,
            msg=True,
            engine=engine,
        )
        assign_path = fr"{MAIN_PATH}\mip_task_assignments.csv"
        shifts_path = fr"{MAIN_PATH}\mip_ot_assignments.csv"

    if getattr(mip, "assignment_report", None) is not None and not mip.assignment_report.empty:
        mip.assignment_report.to_csv(assign_path, index=False)

    if getattr(mip, "ot_summary", None) is not None and not mip.ot_summary.empty:
        mip.ot_summary.to_csv(shifts_path, index=False)

    print("MIP status:", mip.status)
    checker = mip.as_checker_like()

    fig = Charts.plot_capacity_curve(checker, config.bucket_size)
    fig.show()

    fig = Charts.plot_gantt_with_assignments(checker=mip.as_checker_like(),
                                             assignments_df=mip.assignment_report,
                                             show_task_labels=True)
    fig.show(renderer="browser")

    fig = Charts.plot_real_work_hours(checker=mip, assignments_df=mip.assignment_report, sort="desc")
    fig.show(renderer="browser")


if __name__ == "__main__":
    main()

