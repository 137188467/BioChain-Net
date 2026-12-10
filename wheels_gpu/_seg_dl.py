"""多连接分段并行下载大轮子（rocm-sdk-core ~830MB），断点续传+每段重试。"""
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

URL = sys.argv[1] if len(sys.argv) > 1 else "https://stable.repo.amd.com/rocm/whl-next/rocm-sdk-core/rocm_sdk_core-10.2.0-py3-none-win_amd64.whl"
DEST = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "rocm_sdk_core-10.2.0-py3-none-win_amd64.whl"
TOTAL = int(sys.argv[3]) if len(sys.argv) > 3 else 829862637
NCONN = 8
CHUNK = 4 * 1024 * 1024
TIMEOUT = 30
RETRIES = 6

prefix = DEST.stat().st_size if DEST.exists() else 0
if prefix >= TOTAL:
    print("core already complete", flush=True)
    sys.exit(0)
# 确保文件扩展到总长（稀疏），各线程写各自区间
with DEST.open("ab") as f:
    f.truncate(TOTAL)

remaining = TOTAL - prefix
seg = remaining // NCONN
bounds = []
for i in range(NCONN):
    s = prefix + i * seg
    e = prefix + (i + 1) * seg if i < NCONN - 1 else TOTAL
    bounds.append((s, e))

lock = threading.Lock()
progress = [prefix]


def worker(s, e):
    off = s
    fh = open(DEST, "r+b")
    while off < e:
        end = min(off + CHUNK - 1, e - 1)
        ok = False
        for attempt in range(RETRIES):
            try:
                req = urllib.request.Request(URL, headers={"Range": f"bytes={off}-{end}"})
                r = urllib.request.urlopen(req, timeout=TIMEOUT)
                data = r.read()
                if len(data) != end - off + 1:
                    raise IOError("short read")
                fh.seek(off)
                fh.write(data)
                off += len(data)
                ok = True
                break
            except Exception as ex:
                time.sleep(1.5 * (attempt + 1))
        if not ok:
            print(f"[FAIL] segment {s} stuck at {off}", flush=True)
            fh.close()
            return
        with lock:
            progress[0] += len(data)
            if progress[0] // (32 * 1024 * 1024) != (progress[0] - len(data)) // (32 * 1024 * 1024):
                print(f"  core {progress[0]}/{TOTAL} ({100*progress[0]//TOTAL}%)", flush=True)
    fh.close()


threads = [threading.Thread(target=worker, args=b) for b in bounds]
for t in threads:
    t.start()
for t in threads:
    t.join()
size = DEST.stat().st_size
print(f"[done] core size={size} expected={TOTAL} ok={size==TOTAL}", flush=True)