import sys
import pandas as pd
import pulp
from datetime import datetime

ROOM_FILE = "class_quotas_e_campus.csv"
COURSE_FILE = "acilan_dersler.csv"
SCHEDULE_FILE = "schedule.csv"
PENALTY = 1000
DEFAULT_MULTIPLIERS = [0.9, 1.0, 1.1]

def split_day_time(val):
    if "." not in val:
        return None, None, None
    weekday, times = val.split(".", 1)
    start, end = map(str.strip, times.split("-"))
    return weekday.strip(), start, end

def calculate_unused_seat_hours(data_frame, room_column, room_capacities):
    total = 0
    for _, row in data_frame.iterrows():
        capacity = room_capacities.get(row[room_column], 0)
        students = row["enrollment"]
        try:
            start = pd.to_datetime(row["start"], format="%H:%M")
            end = pd.to_datetime(row["end"], format="%H:%M")
        except ValueError:
            continue
        hours = (end - start).seconds / 3600
        total += max(capacity - students, 0) * hours
    return total

def run_optimizer(schedule_df, rooms_df):
    prob = pulp.LpProblem("ClassroomAssignment", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("assign", ((i, j) for i in schedule_df.index for j in rooms_df.index), cat="Binary")
    z = pulp.LpVariable.dicts("skip", schedule_df.index, cat="Binary")

    prob += pulp.lpSum([
        x[i, j] * (rooms_df.loc[j, "capacity"] - schedule_df.loc[i, "enrollment"]) *
        ((schedule_df.loc[i, "end_dt"] - schedule_df.loc[i, "start_dt"]).total_seconds() / 3600)
        for i in schedule_df.index for j in rooms_df.index
    ]) + pulp.lpSum([z[i] * PENALTY for i in schedule_df.index])

    for i in schedule_df.index:
        prob += pulp.lpSum([x[i, j] for j in rooms_df.index]) + z[i] == 1
        for j in rooms_df.index:
            prob += x[i, j] * schedule_df.loc[i, "enrollment"] <= rooms_df.loc[j, "capacity"]

    for j in rooms_df.index:
        for day in schedule_df["weekday"].unique():
            same_day = schedule_df[schedule_df["weekday"] == day]
            for i1 in same_day.index:
                for i2 in same_day.index:
                    if i1 >= i2:
                        continue
                    s1, e1 = schedule_df.loc[i1, "start_dt"], schedule_df.loc[i1, "end_dt"]
                    s2, e2 = schedule_df.loc[i2, "start_dt"], schedule_df.loc[i2, "end_dt"]
                    if s1 < e2 and s2 < e1:
                        prob += x[i1, j] + x[i2, j] <= 1

    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=90))

    assigned = []
    for i in schedule_df.index:
        for j in rooms_df.index:
            if pulp.value(x[i, j]) == 1:
                assigned.append({
                    "course_code": schedule_df.loc[i, "course_code_full"],
                    "day": schedule_df.loc[i, "weekday"],
                    "start": schedule_df.loc[i, "start"],
                    "end": schedule_df.loc[i, "end"],
                    "enrollment": schedule_df.loc[i, "enrollment"],
                    "room": rooms_df.loc[j, "room"],
                    "room_capacity": rooms_df.loc[j, "capacity"]
                })
    return pd.DataFrame(assigned)

def run_sensitivity(multipliers):
    rooms_df = pd.read_csv(ROOM_FILE)
    rooms_df["Name"] = rooms_df["Name"].str.strip()
    rooms_df = rooms_df.rename(columns={"Name": "room", "Teaching Capacity": "capacity"})
    rooms_df.dropna(subset=["room", "capacity"], inplace=True)
    rooms_df["capacity"] = rooms_df["capacity"].astype(int)

    courses_df = pd.read_csv(COURSE_FILE)
    courses_df["Course Code"] = courses_df["Course Code"].str.extract(r"([A-Za-z]+\d+)")[0]
    courses_df = courses_df.rename(columns={"Course Code": "course_code", "Existing": "enrollment"})

    schedule_df = pd.read_csv(SCHEDULE_FILE, usecols=["raw", "day1", "venue1"])
    schedule_df.dropna(subset=["day1", "venue1"], inplace=True)
    schedule_df["raw"] = schedule_df["raw"].astype(str).str.strip()
    schedule_df["course_code_full"] = schedule_df["raw"]
    schedule_df["course_code_base"] = schedule_df["raw"].str.extract(r"([A-Za-z]+\d+)")[0]

    schedule_df = schedule_df.merge(courses_df, left_on="course_code_base", right_on="course_code", how="inner")
    schedule_df[["weekday", "start", "end"]] = schedule_df["day1"].apply(split_day_time).apply(pd.Series)
    schedule_df.dropna(subset=["weekday", "start", "end"], inplace=True)
    schedule_df["start_dt"] = pd.to_datetime(schedule_df["start"], format="%H:%M", errors="coerce")
    schedule_df["end_dt"] = pd.to_datetime(schedule_df["end"], format="%H:%M", errors="coerce")
    schedule_df.drop_duplicates(subset=["course_code_full", "weekday", "start", "end"], inplace=True)

    results = []

    for m in multipliers:
        sched_m = schedule_df.copy()
        sched_m["enrollment"] = (sched_m["enrollment"] * m).round().astype(int)

        print(f"Running multiplier {m:.2f}")
        assigned_df = run_optimizer(sched_m, rooms_df)

        assigned_df.to_csv(f"optimized_rooms_{int(m*100)}pct.csv", index=False)
        unassigned = len(sched_m) - len(assigned_df)
        unused = calculate_unused_seat_hours(assigned_df, "room", rooms_df.set_index("room")["capacity"].to_dict())

        results.append({
            "multiplier": f"{m:.2f}",
            "assigned": len(assigned_df),
            "unassigned": unassigned,
            "seat_hours": round(unused, 1)
        })

    summary_df = pd.DataFrame(results)
    summary_df.to_csv("seat_hours_summary.csv", index=False)
    print("\nSensitivity Results")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    multipliers = [float(m) for m in sys.argv[1:]] if len(sys.argv) > 1 else DEFAULT_MULTIPLIERS
    run_sensitivity(multipliers)
