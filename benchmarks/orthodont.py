"""Convert the observed Potthoff-Roy data to the two headerless CLI layouts."""

import csv
import sys
from pathlib import Path

with (Path(__file__).resolve().parents[1] / "data/Orthodont.csv").open() as src:
    subjects = {}
    for row in csv.DictReader(src):
        arm = int(row["Sex"] == "Male")
        age = int(row["age"])
        subject = row["Subject"]
        value = row["distance"]
        if sys.argv[1:] == ["fit"]:
            print(subject, (age - 8) // 2, value, 1, age - 11, arm, sep=",")
        elif sys.argv[1:] == ["mi"]:
            subjects.setdefault(subject, [arm]).append(value)
        else:
            sys.exit("expected fit or mi")
    for i, (arm, baseline, a, b, c) in enumerate(subjects.values()):
        # Mask selected final measurements solely to exercise sensitivity analyses.
        mask = i % 5 == 0
        print(arm, baseline, 2 if mask else 3, a, b, "NA" if mask else c, sep=",")
