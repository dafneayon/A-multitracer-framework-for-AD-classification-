"""Reads all IDA XML files in raw/ and extracts demographic and clinical data per image (imageUID)."""
import glob, re, pandas as pd
pat = {k: re.compile(v) for k, v in dict(
    subject=r"<subjectIdentifier>([^<]+)", group=r"<researchGroup>([^<]+)", sex=r"<subjectSex>([^<]+)",
    age=r"<subjectAge>([^<]+)", visit=r"<visitIdentifier>([^<]+)", apoe1=r'item="APOE A1">([^<]+)',
    apoe2=r'item="APOE A2">([^<]+)', mmse=r'attribute="MMSCORE">([^<]+)', cdr=r'attribute="CDGLOBAL">([^<]+)',
    gds=r'attribute="GDTOTAL">([^<]+)', faq=r'attribute="FAQTOTAL">([^<]+)', date=r"<dateAcquired>([^<]+)",
    image_uid=r"<imageUID>([^<]+)").items()}
rows = []
for f in glob.glob("raw/**/*.xml", recursive=True):
    s = open(f, errors="ignore").read()
    r = {k: (p.search(s).group(1).strip() if p.search(s) else None) for k, p in pat.items()}
    r["file"] = f
    # the XML may list the processed image in addition to the raw one: take the I<ID> from the file name
    m = re.search(r"_I(\d+)\.xml$", f)
    r["image_id"] = "I" + m.group(1) if m else ("I" + r["image_uid"] if r["image_uid"] else None)
    rows.append(r)
x = pd.DataFrame(rows).drop_duplicates("image_id")
x.to_csv("metadata/ida_xml_todos.csv", index=False)
print(len(rows), "XML ->", len(x), "imágenes únicas")
