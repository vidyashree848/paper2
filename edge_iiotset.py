"""
Run:  python prepare_edge_iiotset.py "C:\\Users\\YOU\\Downloads\\archive.zip"
(or pass the folder where you already unzipped it). Copy the whole output back to Claude.
It finds the ML CSV inside the zip, extracts it to .\\data\\, and prints the columns and label counts.
"""
import sys, os, zipfile
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else input("Path to the Kaggle zip or unzipped folder: ").strip().strip('"')
os.makedirs("data", exist_ok=True)

csvs = []  # (name, size, opener)
if os.path.isfile(src) and src.lower().endswith(".zip"):
    z = zipfile.ZipFile(src)
    for i in z.infolist():
        if i.filename.lower().endswith(".csv"):
            csvs.append((i.filename, i.file_size, ("zip", z, i)))
else:
    for root, _, files in os.walk(src):
        for f in files:
            if f.lower().endswith(".csv"):
                p = os.path.join(root, f); csvs.append((p, os.path.getsize(p), ("file", p, None)))

print(f"Found {len(csvs)} CSV files:")
for n, s, _ in sorted(csvs, key=lambda t: -t[1])[:25]:
    print(f"  {s/1e6:9.1f} MB  {n}")
if not csvs:
    sys.exit("No CSV files found. Check the path.")

pick = next((c for c in csvs if "ml-edgeiiot" in c[0].lower()), None) or \
       next((c for c in csvs if "dnn-edgeiiot" in c[0].lower()), None) or max(csvs, key=lambda c: c[1])
name, size, (kind, a, b) = pick
out = os.path.join("data", "edge_iiot.csv")
print(f"\nUsing: {name} ({size/1e6:.1f} MB) -> {out}")
if kind == "zip":
    with a.open(b) as fi, open(out, "wb") as fo:
        while True:
            chunk = fi.read(1 << 20)
            if not chunk: break
            fo.write(chunk)
else:
    import shutil; shutil.copyfile(a, out)

df = pd.read_csv(out, nrows=50000, low_memory=False, skipinitialspace=True)
df.columns = [c.strip() for c in df.columns]
print("\nshape (first 50000 rows):", df.shape)
print("columns:", list(df.columns))
print("\nnumeric columns:", int(df.select_dtypes('number').shape[1]), "| text columns:", list(df.select_dtypes(exclude='number').columns))
for c in df.columns:
    if df[c].nunique() <= 30 and (c.lower().startswith("attack") or "label" in c.lower() or "type" in c.lower()):
        print(f"\n{c}:", dict(df[c].value_counts()))
print("\nDone. Send this output to Claude.")
