import hashlib
import json
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import requests

KERMANY_API = "https://data.mendeley.com/public-api/datasets/rscbjbr9sj/files?folder_id=root&version=3"
KERMANY_RECORD = {"filename": "ZhangLabData.zip", "bytes": 8441154111,
                  "sha256": "acbc42869440eec719361942d0ba560f132742230262f22e78bfb93eb5ea4563",
                  "download_url": "https://data.mendeley.com/public-files/datasets/rscbjbr9sj/files/810b2ce2-11c3-4424-996e-3bef36600907/file_downloaded"}
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
def file_record(api_url):
    r = requests.get(api_url, headers=UA, timeout=60)
    r.raise_for_status()
    rec = r.json()[0]
    return {"filename": rec["filename"], "download_url": rec["content_details"]["download_url"],
            "bytes": int(rec["content_details"]["size"]), "sha256": rec["content_details"]["sha256_hash"]}
def download(url, part, size):
    for attempt in range(20):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            return
        if have:
            with open(part, "rb") as f:
                head = f.read(2)
            if have > size or head != b"PK":
                part.unlink()
                have = 0
        h = dict(UA)
        if have:
            h["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=h, stream=True, timeout=120, allow_redirects=True) as r:
                if r.status_code == 403:
                    raise PermissionError("Mendeley Data refused the automated download (HTTP 403). Download "
                                          "ZhangLabData.zip in a browser and place it in Drive as cache/kermany.zip")
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                mode = "ab" if r.status_code == 206 and have else "wb"
                done = have if mode == "ab" else 0
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 24):
                        f.write(chunk)
                        done += len(chunk)
                        print(f"\r{done / 1e9:.2f} of {size / 1e9:.2f} GB", end="")
            print()
        except (requests.RequestException, RuntimeError) as e:
            print("retry", attempt + 1, e)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError("download did not complete")
KEEP = {"kermany": re.compile(r"(^|/)(CNV|DME|DRUSEN|NORMAL)-\d+-\d+\.jpe?g$", re.IGNORECASE)}
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
def extract(zpath, dst, keep):
    inner = []
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            is_zip = m.filename.lower().endswith(".zip")
            if m.is_dir() or (keep is not None and not keep.search(m.filename) and not is_zip):
                continue
            out = z.extract(m, dst)
            if is_zip:
                inner.append(Path(out))
    for f in inner:
        extract(f, f.parent, keep)
        f.unlink()


def fetch_data(base, local="/content/data"):
    provenance = {}
    sources = {"kermany": KERMANY_API}
    for name, url in sources.items():
        dst = Path(f"{local}/{name}")
        cache = Path(f"{base}/cache/{name}.tar")
        if not (dst / ".extracted").exists():
            if cache.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["tar", "-xf", str(cache), "-C", str(dst.parent)], check=True)
            else:
                cache.parent.mkdir(parents=True, exist_ok=True)
                rec = dict(KERMANY_RECORD)
                zpath = Path(f"{base}/cache/{name}.zip")
                supplied = [p for p in [Path(f"{base}/cache/{rec['filename']}"), Path(f"{base}/raw/kermany/{rec['filename']}")] if p.exists()]
                user_file = bool(supplied) and not zpath.exists()
                if user_file:
                    zpath = supplied[0]
                elif not zpath.exists():
                    part = Path(f"{base}/cache/{name}.zip.part")
                    download(rec["download_url"], part, rec["bytes"])
                    part.rename(zpath)
                digest = sha256(zpath)
                if digest != rec["sha256"]:
                    if not user_file:
                        zpath.unlink()
                    raise RuntimeError(f"SHA-256 mismatch for {zpath}: got {digest}, expected {rec['sha256']} from Mendeley Data")
                info = {"record": "doi 10.17632/rscbjbr9sj.3", "filename": rec["filename"], "bytes": zpath.stat().st_size, "sha256": digest,
                        "sha256_matches_mendeley": True}
                extract(zpath, dst, KEEP[name])
                (dst / ".extracted").write_text(json.dumps(info))
                tmp = cache.with_suffix(".tar.tmp")
                subprocess.run(["tar", "-cf", str(tmp), "-C", str(dst.parent), name], check=True)
                tmp.rename(cache)
                if not user_file:
                    zpath.unlink()
        provenance[name] = json.loads((dst / ".extracted").read_text())
        provenance[name]["cache_bytes"] = cache.stat().st_size if cache.exists() else None
    octdl_dst = Path(f"{local}/octdl")
    if not (octdl_dst / ".extracted").exists():
        octdl_dst.mkdir(parents=True, exist_ok=True)
        files = {}
        for f in sorted(Path(f"{base}/raw/octdl").rglob("*")):
            if not f.is_file():
                continue
            rel = str(f.relative_to(f"{base}/raw/octdl"))
            files[rel] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
            if f.name.lower().endswith(".zip"):
                extract(f, octdl_dst, None)
            else:
                target = octdl_dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, target)
        if not files:
            raise FileNotFoundError(f"no OCTDL files in {base}/raw/octdl")
        (octdl_dst / ".extracted").write_text(json.dumps({"source": "USE_YOUR_PATH/raw/octdl", "files": files}))
    provenance["octdl"] = json.loads((octdl_dst / ".extracted").read_text())
    Path(f"{base}/splits").mkdir(parents=True, exist_ok=True)
    Path(f"{base}/splits/source_files.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance["kermany"], indent=2))
    print("octdl files:", len(provenance["octdl"]["files"]))
    return provenance
