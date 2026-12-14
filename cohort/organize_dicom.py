"""
Organizes the DICOM files downloaded from IDA according to the master list (scans_master_v2.csv).

- Finds all I<id> folders under $DATA_ROOT/raw (in any subfolder: "ADNI 4", "ADNI 6", ...).
- An image is accepted only if its Image ID is in the master list, it has >= 1 .dcm file,
  no .dcm file is 0 bytes and the .dcm files carry the DICOM signature ("DICM").
- If the same Image ID appears in several folders (repeated downloads), the complete copy
  with the most files is used; the others are reported as duplicates.
- Images that are not in the master list (other visits of the same participant, early frames, etc.)
  are NOT used: they are listed in images_not_used.csv.
- Creates symbolic links (nothing is copied or deleted):
      $DATA_ROOT/dicom/<TRACER>/<SUBJECT>/<IMAGE_ID>  ->  original folder in raw/
  so that each participant has exactly one image per tracer.

Idempotent: it can be re-run whenever more data are downloaded.
Usage: python3 cohort/organize_dicom.py
"""
import os
import re
import shutil
import pandas as pd

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
RAW = os.path.join(BASE, "raw")
OUT = os.path.join(BASE, "dicom")
COH = os.path.join(BASE, "cohort")

master = pd.read_csv(os.path.join(COH, "scans_master_v2.csv"))
master_ids = set(master.image_id)


def check_folder(path):
    dcm = [f for f in os.listdir(path) if f.lower().endswith(".dcm")]
    if not dcm:
        return 0, "no_dcm"
    sizes = [os.path.getsize(os.path.join(path, f)) for f in dcm]
    if any(s == 0 for s in sizes):
        return len(dcm), f"incomplete ({sum(s == 0 for s in sizes)}/{len(dcm)} files with 0 bytes)"
    with open(os.path.join(path, dcm[0]), "rb") as h:
        if h.read(132)[128:132] != b"DICM":
            return len(dcm), "no_es_dicom"
    return len(dcm), "OK"


# 1) inventory of all copies found
found = []
for root, dirs, files in os.walk(RAW):
    name = os.path.basename(root)
    if re.fullmatch(r"I\d+", name):
        n, status = check_folder(root)
        rel = os.path.relpath(root, RAW).split(os.sep)
        subject = next((p for p in rel if re.fullmatch(r"\d{3}_S_\d+", p)), None)
        if n == 0 and status == "no_dcm":
            continue  # XML-only folders (metadata) are ignored
        found.append(dict(image_id=name, subject=subject, path=root, n_dcm=n, status=status,
                          download=rel[0], series_desc=rel[-3] if len(rel) >= 3 else ""))
inv = pd.DataFrame(found, columns=["image_id", "subject", "path", "n_dcm", "status", "download", "series_desc"])

# 2) choose one copy per Image ID (complete and with the most files)
inv["ok"] = inv.status.eq("OK")
inv = inv.sort_values(["image_id", "ok", "n_dcm"], ascending=[True, False, False])
best = inv.drop_duplicates("image_id")
dups = inv[inv.duplicated("image_id")]

# 3) split into used / not used
used = best[best.image_id.isin(master_ids)]
not_used = best[~best.image_id.isin(master_ids)]

# 4) create links (rebuilt from scratch to reflect the current state)
if os.path.isdir(OUT):
    shutil.rmtree(OUT)
m = master.set_index("image_id")
linked = []
for _, r in used[used.ok].iterrows():
    t, s = m.at[r.image_id, "tracer"], m.at[r.image_id, "subject"]
    if r.subject and r.subject != s:
        print(f"WARNING: {r.image_id} is in the folder of {r.subject} but the master says {s}; skipped")
        continue
    dst = os.path.join(OUT, t, s, r.image_id)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(r.path, dst)
    linked.append(r.image_id)

# 5) status of each scan in the master list
st = master.copy()
bi = best.set_index("image_id")
st["status"] = st.image_id.map(bi["status"]).fillna("MISSING")
st["n_dcm"] = st.image_id.map(bi["n_dcm"]).fillna(0).astype(int)
st["download_source"] = st.image_id.map(bi["download"])
st["organized"] = st.image_id.isin(linked)
st.to_csv(os.path.join(COH, "download_status.csv"), index=False)
not_used.to_csv(os.path.join(COH, "images_not_used.csv"), index=False)
dups.to_csv(os.path.join(COH, "duplicate_copies.csv"), index=False)

for t in ["FDG", "AV45"]:
    ids = st[(st.tracer == t) & ~st.organized].image_id.str[1:].tolist()
    with open(os.path.join(COH, f"missing_{t}_noprefix.txt"), "w") as f:
        f.write(",".join(ids) + "\n")

print("=== Status of the 858 scans in the master ===")
print(pd.crosstab([st.tracer, st.source], st.status.str.split(" ").str[0], margins=True))
print(f"\nOrganized in {OUT}: {len(linked)} images "
      f"({st[st.organized].subject.nunique()} subjects)")
print(f"Downloaded images NOT in the master (not used): {len(not_used)}")
print(f"Duplicate copies of the same Image ID (the best one was used): {len(dups)}")
print("Missing per tracer -> cohort/missing_<TRACER>_noprefix.txt")
