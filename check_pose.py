import glob
import numpy as np

miss, conf, lens, bad, rows = [], [], [], [], []

for f in glob.glob("data/pose/*.npy"):
    try:
        a = np.load(f)
        m = np.isnan(a[:, 0, 0]).mean()
        lens.append(len(a))
        miss.append(m)
        conf.append(np.nanmean(a[:, :, 2]))
        rows.append((f.split("\\")[-1], len(a), m))
    except Exception as e:
        bad.append((f, str(e)))

print(len(lens), "videos loaded,", len(bad), "unreadable")
print("frames per video: mean", np.mean(lens), "min", np.min(lens))
print("no-person rate: mean", np.mean(miss), "worst", np.max(miss))
print("mean conf:", np.nanmean(conf))
print(bad[:5])

rows.sort(key=lambda r: -r[2])
print("worst 10:", rows[:10])
for t in (0.2, 0.5):
    print(f"videos with > {int(t*100)}% missing:", sum(r[2] > t for r in rows))
print("videos with < 15 frames:", sum(r[1] < 15 for r in rows))