"""
Checks the images downloaded from IDA against scans_master_v2.csv.

IDA stores each image as  .../ADNI/<subject>/<series>/<date>/I<id>/*.dcm
The script finds all I<id> folders under raw/ and counts their .dcm files.

Usage:  python3 cohort/verify_download.py
Output: cohort/download_status.csv  (one row per scan of the master list)
"""
import os
import re
import pandas as pd

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
RAW = os.path.join(BASE, "raw")
master = pd.read_csv(os.path.join(BASE, "cohort", "scans_master_v2.csv"))

found = {}  # image_id -> (path, n_dcm)
for root, dirs, files in os.walk(RAW):
    name = os.path.basename(root)
    if re.fullmatch(r"I\d+", name):
        n_dcm = sum(f.lower().endswith(".dcm") for f in files)
        prev = found.get(name)
        if prev is None or n_dcm > prev[1]:
            found[name] = (root, n_dcm)

master["folder"] = master.image_id.map(lambda i: found.get(i, (None, 0))[0])
master["n_dcm"] = master.image_id.map(lambda i: found.get(i, (None, 0))[1])
master["dl_status"] = "MISSING"
master.loc[master.folder.notna() & (master.n_dcm == 0), "dl_status"] = "xml_only_no_dcm"
master.loc[master.n_dcm > 0, "dl_status"] = "OK"

extra = sorted(set(found) - set(master.image_id))
out = os.path.join(BASE, "cohort", "download_status.csv")
master.to_csv(out, index=False)

print(pd.crosstab([master.tracer, master.source], master.dl_status, margins=True))
print(f"\nDownloaded I<id> folders NOT in the master (ignored): {len(extra)}")
missing = master[master.dl_status != "OK"]
if len(missing):
    for t in ["FDG", "AV45"]:
        ids = missing[missing.tracer == t].image_id.str[1:].tolist()
        if ids:
            p = os.path.join(BASE, "cohort", f"missing_{t}_noprefix.txt")
            open(p, "w").write(",".join(ids) + "\n")
            print(f"Missing {len(ids)} {t} -> {p}")
print(f"\nDetails: {out}")
