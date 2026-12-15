import argparse, os, time
import numpy as np
from remotezip import RemoteZip
from src.pose import extract_pose

URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip"

p = argparse.ArgumentParser()
p.add_argument("--start", type=int, default=0)
p.add_argument("--end", type=int, default=5)
p.add_argument("--stride", type=int, default=12)
p.add_argument("--tmp", default="/kaggle/temp/videos")
p.add_argument("--out", default="/kaggle/working/pose")
a = p.parse_args()

os.makedirs(a.tmp, exist_ok=True); os.makedirs(a.out, exist_ok=True)
with RemoteZip(URL) as z:
    names = sorted(n for n in z.namelist() if n.endswith(".mp4"))[a.start:a.end]
    for n in names:
        vid = os.path.basename(n)[:-4]
        if os.path.exists(f"{a.out}/{vid}.npy"):
            continue  # resume: skip finished videos
        t0 = time.time()
        path = z.extract(n, a.tmp)
        kp = extract_pose(path, stride=a.stride)
        np.save(f"{a.out}/{vid}.npy", kp)
        os.remove(path)
        print(vid, kp.shape, f"{time.time()-t0:.1f}s", flush=True)
