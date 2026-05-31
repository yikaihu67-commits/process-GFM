import os
import pandas as pd

os.makedirs('datasets', exist_ok=True)
cases, activities, timestamps, resources = [], [], [], []

for i in range(1, 16):
    case_id = f"Case{i}"
    for j, act in enumerate(["A", "B", "C"]):
        cases.append(case_id)
        activities.append(act)
        timestamps.append(f"2023-01-01T1{j}:00:00+00:00")
        resources.append(f"User{j+1}")

df = pd.DataFrame({
    "case:concept:name": cases,
    "concept:name": activities,
    "time:timestamp": timestamps,
    "org:resource": resources
})
df.to_csv("datasets/smoke_test_log.csv", index=False)
print("微型测试日志已生成: datasets/smoke_test_log.csv")
