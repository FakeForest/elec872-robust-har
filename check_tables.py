"""Check the V3 tables from the bundled trial CSVs. Python standard library only."""
import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict
from math import isclose

root = Path(__file__).resolve().parent / "reference"
def read(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def check(a, b):
    if not isclose(a, float(b), abs_tol=1e-8):
        raise ValueError(f"Mismatch {a} vs {b}")

def aggregate(groups):
    result = defaultdict(list)
    for key, values in groups.items():
        result[key[:-1]].append(mean(values))
    return result

trials = read("stage4/metrics.csv")
assert len(trials) == 810
by_condition = defaultdict(list)
for r in trials:
    key = (r["model"], r["seed"], r["family"], r["condition"])
    by_condition[key].append(float(r["f1"]))
by_type = aggregate(by_condition)
by_fit = aggregate({k:v for k,v in by_type.items() if k[-1] != "clean"})
by_model = aggregate(by_fit)
models = read("stage4/models.csv")
assert len(models) == len(by_model) == 10
print("Tables II and III, equal-family macro-F1")
for row in models:
    m = row["model"]
    value = mean(by_model[(m,)])
    check(value, row["robust"])
    for family in ["clean","gaussian","missing_samples","dropout"]:
        check(mean(mean(v) for k,v in by_type.items() if k[0]==m and k[2]==family), row[family])
    print(f"{m:24} {100*value:6.2f}%")

data = read("a4/runs.csv")
assert len(data) == 720
mixed = [r for r in data if r["condition"] == "mixture"]
table = [r for r in read("a4/summary.csv") if r["condition"] == "mixture"]
assert len(mixed) == 72 and len(table) == 8
print("Table IV, error at 90%, threshold coverage, threshold error")
for row in table:
    sub = [r for r in mixed if (r["model"],r["rule"]) == (row["model"],row["rule"])]
    assert len(sub) == 9
    vals=[]
    for a,b,col in [("wrong_top","k","risk90"),("accepted","N","coverage"),("wrong","accepted","risk")]:
        value=mean(int(r[a])/int(r[b]) for r in sub)
        check(value,row[col])
        vals.append(f"{100*value:.2f}%")
    print(row["model"], row["rule"], *vals)
print("PASS: 810 classification evaluations and 72 mixed-stream decision rows.")
