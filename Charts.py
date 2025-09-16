# Charts.py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import Utilities as util

# ---------- helpers ----------
# Charts.py
def make_time_axis(time_origin, buckets) -> pd.DatetimeIndex:
    """
    Return absolute timestamps: time_origin + buckets_in_minutes.
    - If buckets are already datetime-like, return them as datetimes (no offset).
    - Otherwise, treat buckets as minutes since origin and add as timedelta.
    """
    # Ensure origin is a Timestamp
    origin = pd.to_datetime(time_origin)

    b = np.asarray(buckets)

    # Case 1: buckets somehow already datetimes (DatetimeIndex / datetime64)
    if np.issubdtype(b.dtype, np.datetime64):
        return pd.to_datetime(b)

    # Case 2: buckets are minutes (ints/floats) -> convert to timedelta
    # (robust to dtype: coerces to float, then to int minutes safely)
    b = pd.to_numeric(b, errors="coerce")  # NaNs would blow up; ensure inputs are clean upstream
    if np.isnan(b).any():
        raise ValueError("Buckets contain NaN after numeric coercion; check timeline construction.")

    # Use integer minutes if possible
    if np.allclose(b, np.round(b)):
        b = np.round(b).astype("int64")

    return origin + pd.to_timedelta(b, unit="m")

def _minute_to_dt(origin, minutes):
    return origin + pd.to_timedelta(minutes, unit="m")

def _merge_intervals(pairs):
    if not pairs:
        return []
    df = pd.DataFrame(pairs, columns=["s", "e"]).sort_values("s")
    merged = []
    cur_s, cur_e = None, None
    for s, e in df[["s", "e"]].itertuples(index=False, name=None):
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged

def plot_capacity_curve(checker, bucket_size) -> go.Figure:
    """
    Stair-step chart using *new* supply computed from checker.shifts (base+OT):
      - Blue area = Supply (from shifts’ ShiftStartMin/ShiftEndMin, plus OT if assignments exist)
      - Red area  = Demand (from tasks)
      - Red bands = windows where Demand > Supply (after OT)
    """
    buckets    = np.asarray(checker.buckets, dtype=float)
    bucket_min = int(bucket_size)
    x_axis     = make_time_axis(checker.time_origin, buckets)

    # Demand from tasks (does not rely on checker.demand)
    demand = util.build_demand_curve(checker.tasks, buckets, bucket_min).astype(float)

    # Base supply from the *current* shifts (these should reflect your “new shifts” = base + OT if you’ve
    # already extended start/end; otherwise we’ll add OT explicitly from assignments)
    base_supply = util.build_supply_curve(checker.shifts, buckets, bucket_min).astype(float)

    # If OT assignments are available, add their headcount curve
    ot_used = util.ot_curve_from_assignments(getattr(checker, "ot_assignments", None), buckets, bucket_min)
    new_supply = base_supply + ot_used

    # Stepwise curves
    x_supply, y_supply = util.make_stepwise_curve(bucket_min, x_axis, new_supply)
    x_demand, y_demand = util.make_stepwise_curve(bucket_min, x_axis, demand)

    fig = go.Figure()

    # Supply (filled)
    fig.add_trace(go.Scatter(
        x=x_supply, y=y_supply, mode="lines", line_shape="hv",
        name="Supply (new shifts: roster + OT)", fill="tozeroy",
        hovertemplate="Time: %{x}<br>Supply: %{y:.0f}<extra></extra>",
    ))

    # Demand (filled)
    fig.add_trace(go.Scatter(
        x=x_demand, y=y_demand, mode="lines", line_shape="hv",
        name="Demand (employees required)", fill="tozeroy",
        hovertemplate="Time: %{x}<br>Demand: %{y:.0f}<extra></extra>",
    ))

    # Infeasible shading AFTER OT (Demand > new supply)
    infeasible_mask = (demand > new_supply)
    windows = util.find_infeasible_windows(buckets, infeasible_mask, bucket_min, checker.time_origin)
    for x0, x1 in windows:
        fig.add_shape(
            type="rect",
            xref="x", x0=x0, x1=x1,
            yref="paper", y0=0, y1=1,
            fillcolor="red", opacity=0.18, line_width=0, layer="below",
        )

    fig.update_layout(
        title="Demand vs Supply (New Shifts: Roster + OT)",
        xaxis_title="Time", yaxis_title="Employees",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=60, b=40),
        hovermode="x unified",
    )
    return fig

def plot_capacity_curve_OT(checker, ga, prefer_new_supply: bool = True, show_base: bool = True) -> go.Figure:
    """
    Demand vs Supply staircase.

    - If prefer_new_supply=True and 'ga' has OT output, plot New Supply = roster + ga.ot_used
      and shade infeasible AFTER OT (orange). Optionally overlay Base Supply (dotted).
    - If 'ga' is None or has no OT, plot Base Supply and shade infeasible WITHOUT OT (red).

    Uses helpers:
      - make_time_axis(...)
      - util.make_stepwise_curve(...)
      - util.find_infeasible_windows(...)
    """
    # --- axes & series ---
    x_axis = make_time_axis(checker.time_origin, checker.buckets)

    demand      = np.asarray(checker.demand, dtype=float)
    base_supply = np.asarray(checker.supply, dtype=float)
    bucket_min  = int(checker.config.bucket_size)
    buckets     = np.asarray(checker.buckets, dtype=float)

    # --- derive ot_used from 'ga' (preferred) or reconstruct from assignments as fallback ---
    ot_used = None
    if ga is not None:
        # if getattr(ga, "ot_used", None) is not None:
        #     ot_used = np.asarray(ga.ot_used, dtype=float)
        if getattr(ga, "assignments_df", None) is not None and not ga.assignments_df.empty:
            # Rebuild OT headcount per bucket from assignments_df
            T = len(buckets)
            ot_used = np.zeros(T, dtype=float)
            b0 = float(buckets[0])
            step = float(bucket_min)
            # robust bucket index (avoid float eq)
            for bs in ga.assignments_df["bucket_start_min"].astype(float):
                i = int(round((bs - b0) / step))
                if 0 <= i < T:
                    ot_used[i] += 1.0

    use_new = prefer_new_supply and (ot_used is not None)
    supply_to_plot = (base_supply + ot_used) if use_new else base_supply

    # --- stepwise series via helpers ---
    x_supply, y_supply = util.make_stepwise_curve(bucket_min, x_axis, supply_to_plot)
    x_demand, y_demand = util.make_stepwise_curve(bucket_min, x_axis, demand)

    fig = go.Figure()

    # Supply trace (label depends on what we're plotting)
    supply_name = "New Supply (Roster + OT)" if use_new else "Supply (headcount)"
    fig.add_trace(go.Scatter(
        x=x_supply, y=y_supply, mode="lines", line_shape="hv",
        name=supply_name, fill="tozeroy",
        hovertemplate="Time: %{x}<br>" + supply_name + ": %{y:.0f}<extra></extra>"
    ))

    # Demand trace
    fig.add_trace(go.Scatter(
        x=x_demand, y=y_demand, mode="lines", line_shape="hv",
        name="Demand (employees required)", fill="tozeroy",
        hovertemplate="Time: %{x}<br>Demand: %{y:.0f}<extra></extra>"
    ))

    # Optional: overlay base supply for comparison
    if use_new and show_base:
        x_base, y_base = util.make_stepwise_curve(bucket_min, x_axis, base_supply)
        fig.add_trace(go.Scatter(
            x=x_base, y=y_base, mode="lines", line_shape="hv",
            name="Base Supply (rostered)", line=dict(dash="dot"),
            hovertemplate="Time: %{x}<br>Base Supply: %{y:.0f}<extra></extra>"
        ))

    # --- infeasibility shading vs the series we are showing ---
    mask = (demand > supply_to_plot)
    windows = util.find_infeasible_windows(buckets, mask, bucket_min, checker.time_origin)
    shade_color   = "orange" if use_new else "red"
    shade_opacity = 0.18 if use_new else 0.12
    for x0, x1 in windows:
        fig.add_shape(
            type="rect", xref="x", x0=x0, x1=x1,
            yref="paper", y0=0, y1=1,
            fillcolor=shade_color, opacity=shade_opacity, line_width=0, layer="below",
        )

    fig.update_layout(
        title=("Demand vs New Supply (Roster + OT)" if use_new else "Demand vs Supply Over Time (Staircase)"),
        xaxis_title="Time", yaxis_title="Employees",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=60, b=40),
        hovermode="x unified",
    )
    return fig

def plot_capacity_curve_from_summary(checker, ot_summary: pd.DataFrame | None = None, show_base: bool = True) -> go.Figure:
    """
    Plot Demand vs NEW SUPPLY derived from ot_summary (StartOTDT..EndOTDT).
    Falls back to base supply if ot_summary is missing/empty.

    Uses helpers:
      - make_time_axis(...)
      - util.make_stepwise_curve(...)
      - util.find_infeasible_windows(...)
      - util.build_new_supply_from_summary(...)
    """
    origin      = checker.time_origin
    buckets_min = np.asarray(checker.buckets, dtype=float)
    demand      = np.asarray(checker.demand, dtype=float)
    base_supply = np.asarray(checker.supply, dtype=float)
    bucket_min  = int(checker.config.bucket_size)

    # get summary from checker if not passed
    # if ot_summary is None:
    #     ot_summary = getattr(checker, "ot_summary", None)

    # Build NEW supply from summary; if empty, fall back to base
    new_supply = None
    if ot_summary is not None and len(ot_summary) > 0:
        new_supply = util.build_new_supply_from_summary(
            ot_summary=ot_summary,
            buckets_min=buckets_min,
            bucket_size=bucket_min,
            origin_ts=origin,
        )

    use_new = new_supply is not None and new_supply.sum() > 0
    supply_to_plot = new_supply if use_new else base_supply

    # X axis
    x_axis = make_time_axis(origin, buckets_min)

    # Stepwise curves
    x_sup, y_sup = util.make_stepwise_curve(bucket_min, x_axis, supply_to_plot)
    x_dem, y_dem = util.make_stepwise_curve(bucket_min, x_axis, demand)

    fig = go.Figure()

    # Supply line
    supply_name = "New Supply (Roster + OT summary)" if use_new else "Supply (rostered)"
    fig.add_trace(go.Scatter(
        x=x_sup, y=y_sup, mode="lines", line_shape="hv",
        name=supply_name, fill="tozeroy",
        hovertemplate="Time: %{x}<br>" + supply_name + ": %{y:.0f}<extra></extra>"
    ))

    # Demand line
    fig.add_trace(go.Scatter(
        x=x_dem, y=y_dem, mode="lines", line_shape="hv",
        name="Demand", fill="tozeroy",
        hovertemplate="Time: %{x}<br>Demand: %{y:.0f}<extra></extra>"
    ))

    # Optional: overlay base supply when plotting new supply
    if use_new and show_base:
        x_base, y_base = util.make_stepwise_curve(bucket_min, x_axis, base_supply)
        fig.add_trace(go.Scatter(
            x=x_base, y=y_base, mode="lines", line_shape="hv",
            name="Base Supply (rostered)", line=dict(dash="dot"),
            hovertemplate="Time: %{x}<br>Base Supply: %{y:.0f}<extra></extra>"
        ))

    # Shade infeasible AFTER applying new supply
    mask_after = (demand > supply_to_plot)
    windows_after = util.find_infeasible_windows(
        buckets_min, mask_after, bucket_min, origin
    )
    for x0, x1 in windows_after:
        fig.add_shape(
            type="rect", xref="x", x0=x0, x1=x1,
            yref="paper", y0=0, y1=1,
            fillcolor="orange" if use_new else "red",
            opacity=0.18 if use_new else 0.12,
            line_width=0, layer="below",
        )

    fig.update_layout(
        title="Demand vs New Supply (from OT Summary)" if use_new else "Demand vs Supply (No OT summary)",
        xaxis_title="Time", yaxis_title="Employees",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig



def _merge_intervals(pairs):
    if not pairs:
        return []
    df = pd.DataFrame(pairs, columns=["s", "e"]).sort_values("s")
    out, cs, ce = [], None, None
    for s, e in df[["s", "e"]].itertuples(index=False, name=None):
        if cs is None:
            cs, ce = s, e
        elif s <= ce:
            ce = max(ce, e)
        else:
            out.append((cs, ce))
            cs, ce = s, e
    out.append((cs, ce))
    return out


def _dt_from_min(origin, mins):
    return origin + pd.to_timedelta(mins, unit="m")


def _prep_ot_intervals(checker, employees):
    """Build contiguous OT intervals per employee from checker.ot_assignments (if any)."""
    ot_df = getattr(checker, "ot_assignments", None)
    if ot_df is None or ot_df.empty:
        return {emp: [] for emp in employees}

    df = ot_df.copy()
    df["StartDT"] = _dt_from_min(checker.time_origin, df["bucket_start_min"])
    df["EndDT"]   = _dt_from_min(checker.time_origin, df["bucket_end_min"])

    emp2 = {emp: [] for emp in employees}
    for emp, grp in df.groupby("EmployeeName"):
        pairs = list(grp[["StartDT", "EndDT"]].itertuples(index=False, name=None))
        emp2[str(emp)] = _merge_intervals(pairs)
    return emp2


def _prep_assignment_rows(checker, assignments_df: pd.DataFrame | None):
    """
    Normalise an assignment dataframe to columns:
    ['EmployeeName','TaskID','Task','StartDT','EndDT']
    Accepts:
      - MIPScheduler.assignment_report (already has StartDT/EndDT strings)
      - Any df with TaskID + we pull times from checker.tasks
    """
    if assignments_df is None:
        # try to find on checker (MIP path)
        assignments_df = getattr(checker, "assignment_report", None)
        if assignments_df is None or assignments_df.empty:
            return pd.DataFrame(columns=["EmployeeName","TaskID","Task","StartDT","EndDT"])

    df = assignments_df.copy()

    # If it already has StartDT/EndDT as strings/datetimes, keep them
    if {"StartDT","EndDT"}.issubset(df.columns):
        df["StartDT"] = pd.to_datetime(df["StartDT"])
        df["EndDT"]   = pd.to_datetime(df["EndDT"])
        # Task label fallback
        if "Task" not in df.columns:
            df["Task"] = df.get("TaskID", df.index.astype(str))
        # Ensure EmployeeName column exists
        if "EmployeeName" not in df.columns:
            raise ValueError("Assignments need an 'EmployeeName' column.")
        return df[["EmployeeName","TaskID","Task","StartDT","EndDT"]].copy()

    # Else build from TaskID + checker.tasks (TaskStartMin/TaskEndMin)
    if "TaskID" not in df.columns:
        raise ValueError("Assignments must include 'TaskID' or have 'StartDT'/'EndDT' columns.")
    tasks = checker.tasks.reset_index(drop=True).copy()
    tasks["TaskID"] = tasks.index.astype(int).astype(str)

    # Pick a label column from tasks
    label_col = next((c for c in ["Task","TaskName","Description"] if c in tasks.columns), tasks.columns[0])

    tmeta = (tasks
             .set_index("TaskID")
             [[label_col, "TaskStartMin", "TaskEndMin"]]
             .rename(columns={label_col: "Task"}))

    df = df.merge(tmeta, on="TaskID", how="left")
    df["StartDT"] = _dt_from_min(checker.time_origin, df["TaskStartMin"])
    df["EndDT"]   = _dt_from_min(checker.time_origin, df["TaskEndMin"])
    if "Task" not in df.columns:
        df["Task"] = df["TaskID"]
    return df[["EmployeeName","TaskID","Task","StartDT","EndDT"]].copy()


def plot_gantt_with_assignments(
    checker,
    assignments_df: pd.DataFrame | None = None,
    show_task_labels: bool = True,
    show_ot: bool = True,
) -> go.Figure:
    """
    Employees on Y, time on X.
    - Blue bars: rostered shift intervals
    - Red bars : OT intervals (from checker.ot_assignments), optional
    - Grey bars: task ASSIGNMENTS per employee (MIP/other), with optional labels
    """
    origin = checker.time_origin

    # --- Shifts (required)
    shifts = checker.shifts.copy()
    shifts["EmployeeName"] = shifts["EmployeeName"].astype(str)
    shifts["StartDT"] = pd.to_datetime(shifts["StartDT"])
    shifts["EndDT"]   = pd.to_datetime(shifts["EndDT"])

    # --- Employees / lanes
    employees = sorted(shifts["EmployeeName"].unique().tolist())
    idx_map = {emp: i for i, emp in enumerate(employees)}
    n_emp = len(employees)

    # --- OT (optional)
    emp_ot = _prep_ot_intervals(checker, employees) if show_ot else {emp: [] for emp in employees}

    # --- Task ASSIGNMENTS (required for grey bars)
    assign = _prep_assignment_rows(checker, assignments_df)

    # --- Aesthetics
    H_SHIFT = 0.60
    H_TASK  = 0.18

    fig = go.Figure()

    # Legend stubs
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                             line=dict(width=14, color="rgba(100,149,237,0.85)"),
                             name="Rostered shift"))
    if show_ot:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                                 line=dict(width=14, color="rgba(220,20,60,0.85)"),
                                 name="Overtime"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
                             line=dict(width=8, color="rgba(0,0,0,0.35)"),
                             name="Task assignment"))

    # --- Blue roster bars
    for emp, grp in shifts.groupby("EmployeeName"):
        y = idx_map[emp]
        for _, r in grp.iterrows():
            fig.add_shape(
                type="rect",
                x0=r["StartDT"], x1=r["EndDT"],
                y0=y - H_SHIFT/2, y1=y + H_SHIFT/2,
                xref="x", yref="y",
                fillcolor="rgba(100,149,237,0.75)",
                line=dict(width=0), layer="below",
            )

    # --- Red OT bars (merged contiguous per employee)
    if show_ot:
        for emp in employees:
            y = idx_map[emp]
            for s, e in emp_ot.get(emp, []):
                fig.add_shape(
                    type="rect",
                    x0=s, x1=e,
                    y0=y - H_SHIFT/2, y1=y + H_SHIFT/2,
                    xref="x", yref="y",
                    fillcolor="rgba(220,20,60,0.85)",
                    line=dict(width=0), layer="above",
                )

    # --- Grey task ASSIGNMENT bars (only on the assigned employee lane)
    if not assign.empty:
        # If there are *many* tasks, labels can get heavy — allow user to toggle
        for emp, grp in assign.groupby("EmployeeName"):
            if emp not in idx_map:
                continue
            y = idx_map[emp]
            for _, r in grp.iterrows():
                s, e, label = r["StartDT"], r["EndDT"], str(r["Task"])
                x_mid = s + (e - s) / 2

                fig.add_shape(
                    type="rect",
                    x0=s, x1=e,
                    y0=y - H_TASK/2, y1=y + H_TASK/2,
                    xref="x", yref="y",
                    fillcolor="rgba(0,0,0,0.22)",
                    line=dict(width=0), layer="above",
                )
                if show_task_labels:
                    fig.add_annotation(
                        x=x_mid, y=y, text=label,
                        showarrow=False, yanchor="middle", xanchor="center",
                        font=dict(size=8, color="black"),
                    )

    # --- Axes & layout
    fig.update_yaxes(
        tickmode="array",
        tickvals=list(range(n_emp)),
        ticktext=employees,
        title_text="Employees",
        range=[-1, n_emp],
    )
    fig.update_xaxes(title_text="Time", type="date")
    fig.update_layout(
        title="Employee Gantt — Shifts (Blue) • Overtime (Red) • Task Assignments (Grey)",
        margin=dict(l=120, r=20, t=60, b=40),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig

import pandas as pd
import numpy as np
import plotly.graph_objects as go

def plot_real_work_hours(checker, assignments_df: pd.DataFrame | None = None,
                         sort: str = "desc") -> go.Figure:
    """
    Bar chart of total task-assigned hours per employee.
    - If assignments_df is None, tries checker.assignment_report (MIP path).
    - Accepts either:
        * df with ['EmployeeName','StartDT','EndDT'] (strings or datetimes), or
        * df with ['EmployeeName','TaskID'] (we'll pull times from checker.tasks)
    """
    # 1) Get assignments
    if assignments_df is None:
        assignments_df = getattr(checker, "assignment_report", None)
        if assignments_df is None or assignments_df.empty:
            # Nothing to show
            return go.Figure().update_layout(
                title="Real Working Hours by Employee (no assignments found)",
                xaxis_title="Employee", yaxis_title="Hours"
            )

    df = assignments_df.copy()

    # 2) Ensure StartDT/EndDT exist; if not, derive from TaskID + checker.tasks
    if not {"StartDT", "EndDT"}.issubset(df.columns):
        if "TaskID" not in df.columns:
            raise ValueError("Assignments need 'StartDT'/'EndDT' or a 'TaskID' to derive times.")
        tasks = checker.tasks.reset_index(drop=True).copy()
        tasks["TaskID"] = tasks.index.astype(int).astype(str)
        tmeta = tasks.set_index("TaskID")[["TaskStartMin", "TaskEndMin"]]
        df = df.merge(tmeta, on="TaskID", how="left")
        df["StartDT"] = checker.time_origin + pd.to_timedelta(df["TaskStartMin"], unit="m")
        df["EndDT"]   = checker.time_origin + pd.to_timedelta(df["TaskEndMin"], unit="m")
    else:
        df["StartDT"] = pd.to_datetime(df["StartDT"])
        df["EndDT"]   = pd.to_datetime(df["EndDT"])

    # 3) Duration in hours per assignment
    df["Hours"] = (df["EndDT"] - df["StartDT"]).dt.total_seconds() / 3600.0
    df = df[df["Hours"] > 0]  # guard against any zero/negative

    # 4) Sum per employee
    df["EmployeeName"] = df["EmployeeName"].astype(str)
    agg = (df.groupby("EmployeeName", as_index=False)["Hours"]
             .sum()
             .rename(columns={"Hours": "RealWorkingHours"}))

    # 5) Sort
    if sort == "desc":
        agg = agg.sort_values("RealWorkingHours", ascending=False)
    elif sort == "asc":
        agg = agg.sort_values("RealWorkingHours", ascending=True)
    else:  # keep name order
        pass

    # 6) Plotly bar
    fig = go.Figure(go.Bar(
        x=agg["EmployeeName"],
        y=agg["RealWorkingHours"],
        text=[f"{h:.1f}h" for h in agg["RealWorkingHours"]],
        textposition="outside",
        hovertemplate="Employee: %{x}<br>Hours: %{y:.2f}h<extra></extra>",
    ))
    fig.update_layout(
        title="Real Working Hours by Employee (sum of assigned tasks)",
        xaxis_title="Employee",
        yaxis_title="Hours",
        margin=dict(l=40, r=20, t=60, b=80),
    )
    return fig
