"""Classroom assignment optimization vs current schedule comparison."""

from datetime import datetime
import pandas as pd
import pulp

# Load and clean room data
rooms_df = pd.read_csv("class_quotas_e_campus.csv")
rooms_df["Name"] = rooms_df["Name"].str.strip()
rooms_df = rooms_df.rename(columns={"Name": "room", "Teaching Capacity": "capacity"})
rooms_df.dropna(subset=["room", "capacity"], inplace=True)
rooms_df["capacity"] = rooms_df["capacity"].astype(int)

# Load and clean course data
courses_df = pd.read_csv("acilan_dersler.csv")
courses_df["Course Code"] = courses_df["Course Code"].str.extract(r"([A-Za-z]+\d+)")[0]
courses_df = courses_df.rename(columns={"Course Code": "course_code", "Existing": "enrollment"})
courses_df["enrollment"] = courses_df["enrollment"].round().astype(int)

# Load and parse schedule
schedule_df = pd.read_csv("schedule.csv", usecols=["raw", "day1", "venue1"])
schedule_df.dropna(subset=["day1", "venue1"], inplace=True)
schedule_df["raw"] = schedule_df["raw"].astype(str).str.strip()
schedule_df["course_code_full"] = schedule_df["raw"]
schedule_df["course_code_base"] = schedule_df["raw"].str.extract(r"([A-Za-z]+\d+)")[0]
schedule_df = schedule_df.merge(courses_df, left_on="course_code_base", right_on="course_code", how="inner")


def split_day_time(val):
    """Split a value like 'Monday. 10:00-12:00' into weekday, start, end."""
    if "." not in val:
        return None, None, None
    weekday, times = val.split(".", 1)
    start, end = map(str.strip, times.split("-"))
    return weekday.strip(), start, end


schedule_df[["weekday", "start", "end"]] = schedule_df["day1"].apply(split_day_time).apply(pd.Series)
schedule_df.dropna(subset=["weekday", "start", "end"], inplace=True)
schedule_df["start_dt"] = pd.to_datetime(schedule_df["start"], format="%H:%M", errors="coerce")
schedule_df["end_dt"] = pd.to_datetime(schedule_df["end"], format="%H:%M", errors="coerce")
schedule_df.drop_duplicates(subset=["course_code_full", "weekday", "start", "end"], inplace=True)

# Build LP model
prob = pulp.LpProblem("ClassroomAssignment", pulp.LpMinimize)
x = pulp.LpVariable.dicts("assign", ((i, j) for i in schedule_df.index for j in rooms_df.index), cat="Binary")
z = pulp.LpVariable.dicts("skip", schedule_df.index, cat="Binary")

PENALTY = 1000  # Unassigned course penalty

# Objective function
prob += pulp.lpSum([
    x[i, j] * (rooms_df.loc[j, "capacity"] - schedule_df.loc[i, "enrollment"]) *
    ((schedule_df.loc[i, "end_dt"] - schedule_df.loc[i, "start_dt"]).total_seconds() / 3600)
    for i in schedule_df.index for j in rooms_df.index
]) + pulp.lpSum([z[i] * PENALTY for i in schedule_df.index])

# Constraints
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

# Solve
prob.solve(pulp.PULP_CBC_CMD(msg=True, timeLimit=120))

# Extract results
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

optimized_df = pd.DataFrame(assigned)
optimized_df.to_csv("lp_optimized_room_assignments.csv", index=False)


def calculate_unused_seat_hours(data_frame, room_column):
    """Calculate total unused seat-hours for a given DataFrame and room column."""
    room_map = rooms_df.set_index("room")["capacity"].to_dict()
    total = 0
    for _, row in data_frame.iterrows():
        capacity = room_map.get(row[room_column], 0)
        students = row["enrollment"]
        try:
            start = pd.to_datetime(row["start"], format="%H:%M")
            end = pd.to_datetime(row["end"], format="%H:%M")
        except ValueError:
            continue
        hours = (end - start).seconds / 3600
        total += max(capacity - students, 0) * hours
    return total


# Compare with current assignment
schedule_df_cleaned = schedule_df.rename(columns={"venue1": "room"})
schedule_df_cleaned["room"] = schedule_df_cleaned["room"].str.strip()

current_unused = calculate_unused_seat_hours(schedule_df_cleaned, "room")
optimized_unused = calculate_unused_seat_hours(optimized_df, "room")

print(f"\nCurrent assignment unused seat-hours : {current_unused:,.1f}")
print(f"Optimized assignment unused seat-hours : {optimized_unused:,.1f}")
improvement = current_unused - optimized_unused
print(f"Improvement : {improvement:,.1f} fewer unused seat-hours ({100 * improvement / current_unused:.2f}%)")
