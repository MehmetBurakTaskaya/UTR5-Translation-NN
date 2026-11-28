"""Download and extract GSE114002 (Sample et al. 2019, PMID 31267113).

Source : https://ftp.ncbi.nlm.nih.gov/geo/series/GSE114nnn/GSE114002/suppl/
Size   : GSE114002_RAW.tar = 431,175,680 bytes (431.2 MB), holding 10 CSV.gz files
Reason : this is the project's only primary data set -- the random 5' UTR library used for
         training and the designed library holding the natural human UTRs and ClinVar
         variants.

The archive and everything extracted from it land in data/raw/, which is not versioned.
Run from the project root:  python scripts/01_download_data.py
"""

import hashlib
import os
import sys
import tarfile
import time

import requests

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE114nnn/GSE114002/suppl/"
ARCHIVE = "GSE114002_RAW.tar"
EXPECTED_BYTES = 431_175_680

# File name -> compressed size in bytes, as listed by GEO's filelist.txt on 2026-11-28.
EXPECTED_MEMBERS = {
    "GSM3130435_egfp_unmod_1.csv.gz": 63_726_742,
    "GSM3130436_egfp_unmod_2.csv.gz": 32_042_743,
    "GSM3130437_egfp_pseudo_1.csv.gz": 61_776_248,
    "GSM3130438_egfp_pseudo_2.csv.gz": 60_271_680,
    "GSM3130439_egfp_m1pseudo_1.csv.gz": 59_232_988,
    "GSM3130440_egfp_m1pseudo_2.csv.gz": 77_167_673,
    "GSM3130441_mcherry_1.csv.gz": 24_682_596,
    "GSM3130442_mcherry_2.csv.gz": 19_496_310,
    "GSM3130443_designed_library.csv.gz": 17_332_142,
    "GSM4084997_varying_length_25to100.csv.gz": 15_437_518,
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")


def download(url, dest, expected_bytes):
    if os.path.exists(dest) and os.path.getsize(dest) == expected_bytes:
        print("already downloaded, size matches:", dest)
        return
    print("GET", url)
    t0 = time.time()
    sha = hashlib.sha256()
    written = 0
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        reported = int(r.headers.get("Content-Length", 0))
        if reported != expected_bytes:
            raise SystemExit(
                "Content-Length %d does not match the expected %d -- stopping instead of "
                "downloading something else." % (reported, expected_bytes)
            )
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                sha.update(chunk)
                written += len(chunk)
                if written % (50 << 20) < (1 << 20):
                    print("  %5.1f MB  %4.0f s" % (written / 1e6, time.time() - t0))
    if written != expected_bytes:
        raise SystemExit("wrote %d bytes, expected %d" % (written, expected_bytes))
    print("done: %.1f MB in %.0f s" % (written / 1e6, time.time() - t0))
    print("sha256:", sha.hexdigest())


def extract(archive, out_dir):
    """Extract the tar, refusing any member that is not one of the 10 expected CSV.gz."""
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        names = sorted(m.name for m in members)
        if names != sorted(EXPECTED_MEMBERS):
            raise SystemExit("unexpected archive contents: %s" % names)
        for m in members:
            if not m.isfile():
                raise SystemExit("refusing non-regular member: %s" % m.name)
            if m.size != EXPECTED_MEMBERS[m.name]:
                raise SystemExit(
                    "%s is %d bytes, GEO lists %d" % (m.name, m.size, EXPECTED_MEMBERS[m.name])
                )
            dest = os.path.join(out_dir, os.path.basename(m.name))
            if os.path.exists(dest) and os.path.getsize(dest) == m.size:
                continue
            with tf.extractfile(m) as src, open(dest, "wb") as fh:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            print("extracted %-45s %10d bytes" % (m.name, m.size))


def main():
    os.makedirs(RAW, exist_ok=True)
    archive = os.path.join(RAW, ARCHIVE)
    download(BASE + ARCHIVE, archive, EXPECTED_BYTES)
    extract(archive, RAW)
    print("\nfiles in", RAW)
    for name in sorted(os.listdir(RAW)):
        print("  %-45s %12d" % (name, os.path.getsize(os.path.join(RAW, name))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
