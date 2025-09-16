import sys
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import Utilities as util

class CapacityChecker:
    def __init__(self, file_path:str, config: util.CapacityConfig):
        self.config = config
        self.air_data_dic = util.create_dfs(file_path)
        self.shifts = self.air_data_dic["Shift"]
        self.turnarounds = self.air_data_dic["Turnaround"]

        # 1) Time origin
        self.time_origin = util.compute_time_origin(self.shifts, self.turnarounds)

        # 2) Tasks reference (keeps original names)
        self.tasks = util.create_task_reference_table(self.air_data_dic, self.time_origin)

        # 3) Shift minutes
        # self.shifts = self.shifts.copy()
        self.shifts["ShiftStartMin"] = util.minutes_since_origin(self.time_origin, self.shifts["StartDT"])
        self.shifts["ShiftEndMin"] = util.minutes_since_origin(self.time_origin, self.shifts["EndDT"])

        # 4) Buckets & curves
        if self.config.over_time:
            self.buckets = util.build_timeline_buckets_OT(self.tasks, self.shifts, self.config.bucket_size)
            self.demand = util.build_demand_curve(self.tasks, self.buckets, self.config.bucket_size)
            self.supply = util.build_supply_curve(self.shifts, self.buckets, self.config.bucket_size)

        else:
            self.buckets = util.build_timeline_buckets(self.tasks, self.shifts, self.config.bucket_size)
            self.demand = util.build_demand_curve(self.tasks, self.buckets, self.config.bucket_size)
            self.supply = util.build_supply_curve(self.shifts, self.buckets, self.config.bucket_size)




