# Download model Phi-4-mini-instruct dari Hugging Face Bucket MadhanAI
#
# Bucket  : https://huggingface.co/buckets/MadhanAI/Phi-4-mini-instruct-medic
# Endpoint S3 pada contoh asli: https://s3.hf.co/MadhanAI
#   -> S3 tersebut butuh kredensial (AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY),
#      sedangkan bucket ini PUBLIK, jadi cukup pakai endpoint HTTP resolve.
#
# Jalankan: python download_model.py

import json
import os
import sys
import time
import urllib.parse
import urllib.request

OWNER = "MadhanAI"
BUCKET = "Phi-4-mini-instruct-medic"
LOCAL_DIR = os.path.join("models", BUCKET)
BASE = f"https://huggingface.co/buckets/{OWNER}/{BUCKET}"

CHUNK = 4 * 1024 * 1024  # 4 MB


def list_files():
    url = f"https://huggingface.co/api/buckets/{OWNER}/{BUCKET}/tree"
    with urllib.request.urlopen(url, timeout=60) as r:
        data = json.load(r)
    return [(f["path"], f["size"]) for f in data if f["type"] == "file"]


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def download(path, size, dest):
    """Download dengan resume (HTTP Range) bila file parsial sudah ada."""
    url = f"{BASE}/resolve/{urllib.parse.quote(path)}"
    tmp = dest + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0

    if have == size:
        os.replace(tmp, dest)
        print(f"    sudah lengkap, rename -> {os.path.basename(dest)}", flush=True)
        return

    headers = {"User-Agent": "curl/8"}
    if have:
        headers["Range"] = f"bytes={have}-"
        print(f"    resume dari {human(have)}", flush=True)

    req = urllib.request.Request(url, headers=headers)
    start = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "ab") as out:
        if have and resp.status != 206:
            have = 0
            out.seek(0)
            out.truncate()
        done = have
        last = 0.0
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last > 5:
                last = now
                speed = (done - have) / max(now - start, 1e-6)
                pct = done / size * 100 if size else 0
                print(
                    f"    {pct:5.1f}%  {human(done)} / {human(size)}  ({human(speed)}/s)",
                    flush=True,
                )

    if size and os.path.getsize(tmp) != size:
        raise RuntimeError(
            f"ukuran tidak cocok: {os.path.getsize(tmp)} != {size}"
        )
    os.replace(tmp, dest)


def main():
    os.makedirs(LOCAL_DIR, exist_ok=True)
    print(f"Bucket : {BASE}")
    print("Mengambil daftar file...", flush=True)
    files = list_files()
    total = sum(s for _, s in files)
    print(f"{len(files)} file, total {human(total)}\n", flush=True)

    failed = []
    for i, (path, size) in enumerate(files, 1):
        dest = os.path.join(LOCAL_DIR, path.replace("/", "__"))
        print(f"[{i}/{len(files)}] {path} ({human(size)})", flush=True)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            print("    SKIP: sudah ada", flush=True)
            continue
        try:
            download(path, size, dest)
        except Exception as exc:  # noqa: BLE001
            print(f"    GAGAL: {exc}", flush=True)
            failed.append(path)

    print(f"\nSelesai. Tersimpan di: {os.path.abspath(LOCAL_DIR)}", flush=True)
    if failed:
        print(f"{len(failed)} file gagal: {failed}", flush=True)
        print("Jalankan ulang skrip untuk melanjutkan (resume).", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
