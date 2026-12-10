"""AMD ROCm 轮子分块断点续传下载器（应对源站慢速/挂起）。"""
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://stable.repo.amd.com/rocm/whl-next/"
DEST = Path(__file__).resolve().parent
CHUNK = 8 * 1024 * 1024
TIMEOUT = 30
RETRIES = 6

WHEELS = [
    ("torch/torch-2.15.0%2Brocm10.2.0-cp313-cp313-win_amd64.whl",
     "torch-2.15.0+rocm10.2.0-cp313-cp313-win_amd64.whl"),
    ("amd-torch-device-gfx1151/amd_torch_device_gfx1151-2.15.0%2Brocm10.2.0-cp313-cp313-win_amd64.whl",
     "amd_torch_device_gfx1151-2.15.0+rocm10.2.0-cp313-cp313-win_amd64.whl"),
    ("rocm-sdk-device-gfx1151/rocm_sdk_device_gfx1151-10.2.0-py3-none-win_amd64.whl",
     "rocm_sdk_device_gfx1151-10.2.0-py3-none-win_amd64.whl"),
    ("rocm-sdk-core/rocm_sdk_core-10.2.0-py3-none-win_amd64.whl",
     "rocm_sdk_core-10.2.0-py3-none-win_amd64.whl"),
    ("rocm-sdk-libraries/rocm_sdk_libraries-10.2.0-py3-none-win_amd64.whl",
     "rocm_sdk_libraries-10.2.0-py3-none-win_amd64.whl"),
    ("rocm-bootstrap/rocm_bootstrap-0.3.0-py3-none-any.whl",
     "rocm_bootstrap-0.3.0-py3-none-any.whl"),
    ("amd-torch-device-gfx115x/amd_torch_device_gfx115x-2.15.0%2Brocm10.2.0-cp313-cp313-win_amd64.whl",
     "amd_torch_device_gfx115x-2.15.0+rocm10.2.0-cp313-cp313-win_amd64.whl"),
]


def total_size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    r = urllib.request.urlopen(req, timeout=TIMEOUT)
    cr = r.headers.get("Content-Range", "")
    r.read()
    return int(cr.split("/")[-1])


def download(rel, name):
    url = BASE + rel
    dest = DEST / name
    total = total_size(url)
    offset = dest.stat().st_size if dest.exists() else 0
    if offset >= total:
        print(f"[skip] {name} already complete ({total})", flush=True)
        return True
    print(f"[start] {name} resume={offset}/{total}", flush=True)
    with dest.open("ab") as fh:
        while offset < total:
            end = min(offset + CHUNK - 1, total - 1)
            ok = False
            for attempt in range(RETRIES):
                try:
                    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}"})
                    r = urllib.request.urlopen(req, timeout=TIMEOUT)
                    data = r.read()
                    if len(data) != end - offset + 1:
                        raise IOError(f"short read {len(data)}")
                    fh.write(data)
                    fh.flush()
                    offset += len(data)
                    ok = True
                    break
                except Exception as e:
                    print(f"  retry {attempt+1} @{offset}: {repr(e)[:60]}", flush=True)
                    time.sleep(2 * (attempt + 1))
            if not ok:
                print(f"[FAIL] {name} stuck at {offset}/{total}", flush=True)
                return False
            print(f"  {name} {offset}/{total} ({100*offset//total}%)", flush=True)
    print(f"[done] {name} {dest.stat().st_size} bytes", flush=True)
    return True


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for rel, name in WHEELS:
        if only and only not in name:
            continue
        if not download(rel, name):
            sys.exit(1)
    print("ALL WHEELS DOWNLOADED", flush=True)