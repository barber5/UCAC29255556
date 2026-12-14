#!/usr/bin/env python3
"""
Directly fetch official ESA Gaia DR4 data products for a given source_id
from ESA's public Gaia DR4 CDN (using HEALPix quaternary region partitioning
and HTTP Range requests via PyArrow).
"""
import io
import json
import os
import sys
import requests
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

CDN_BASE = "https://gaia-dr4.eu-1.cdn77-storage.com/Gaia/gdr4"
SOURCE_ID = 6077537779376095104
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gaia_dr4_official")


class HTTPFile(io.RawIOBase):
    def __init__(self, url, session=None):
        self.url = url
        self.sess = session or requests.Session()
        h = self.sess.head(url, timeout=20)
        h.raise_for_status()
        self.size = int(h.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        r = self.sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def source_id_to_quat_code(sid: int) -> str:
    hp12 = sid >> 35
    base = hp12 >> 24
    rem = hp12 & ((1 << 24) - 1)
    base_char = f"{base:X}"
    digits = [str((rem >> (2 * i)) & 3) for i in range(11, -1, -1)]
    return base_char + "".join(digits)


def find_matching_files(table_path: str, quat_code: str, sess: requests.Session):
    url = f"{CDN_BASE}/{table_path}/_data_file_sizes.txt"
    r = sess.get(url, timeout=20)
    if r.status_code != 200:
        return []
    matches = []
    for line in r.text.splitlines():
        parts = line.split("\t")
        rel = parts[0].strip()
        if "region=" in rel:
            reg = rel.split("region=")[1].split("/")[0]
            if quat_code.startswith(reg):
                matches.append((rel.lstrip("./"), int(parts[1]) if len(parts) > 1 else 0))
    return matches


def query_parquet_for_source(url: str, sid: int, sess: requests.Session):
    f = HTTPFile(url, sess)
    pf = pq.ParquetFile(f)
    if "source_id" not in pf.schema_arrow.names:
        return None
    sid_idx = pf.schema_arrow.get_field_index("source_id")
    dfs = []
    for rg in range(pf.num_row_groups):
        st = pf.metadata.row_group(rg).column(sid_idx).statistics
        if st is None or (st.min <= sid <= st.max):
            # Read only source_id first to verify presence before pulling all columns
            t_id = pf.read_row_group(rg, columns=["source_id"])
            mask = pc.equal(t_id["source_id"], sid)
            if pc.any(mask).as_py():
                t = pf.read_row_group(rg)
                t_filt = t.filter(pc.equal(t["source_id"], sid))
                dfs.append(t_filt.to_pandas())
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sess = requests.Session()
    qcode = source_id_to_quat_code(SOURCE_ID)
    print(f"Source ID: {SOURCE_ID} -> HEALPix quaternary code: {qcode}")

    tables = [
        ("GaiaSource", "GaiaSource"),
        ("AllSourceAstrometry", "All-source/AllSourceAstrometry"),
        ("AllSourcePhotometry", "All-source/AllSourcePhotometry"),
        ("AllSourceRvs", "All-source/AllSourceRvs"),
        ("AllSourceFlags", "All-source/AllSourceFlags"),
        ("RvsEpochParametersSingle", "Spectroscopy/RvsEpochParametersSingle"),
        ("RvsEpochParametersDouble", "Spectroscopy/RvsEpochParametersDouble"),
        ("RvsMeanSpectrum", "Spectroscopy/RvsMeanSpectrum"),
        ("XpContinuousMeanSpectrum", "Spectroscopy/XpContinuousMeanSpectrum"),
        ("NssAccelerationAstro", "Non-single_stars/NssAccelerationAstro"),
        ("NssNonLinearSpectro", "Non-single_stars/NssNonLinearSpectro"),
        ("NssTwoBodyOrbit", "Non-single_stars/NssTwoBodyOrbit"),
        ("NssMultiplicity", "Non-single_stars/NssMultiplicity"),
        ("ApRvs", "Astrophysical_parameters/ApRvs"),
        ("ApXp", "Astrophysical_parameters/ApXp"),
        ("ApXpSupp", "Astrophysical_parameters/ApXpSupp"),
        ("ApChem", "Astrophysical_parameters/ApChem"),
        ("ApRvsEpoch", "Astrophysical_parameters/ApRvsEpoch"),
    ]

    summary = {}
    for short_name, tpath in tables:
        files = find_matching_files(tpath, qcode, sess)
        if not files:
            print(f"[{short_name}] No matching files found")
            summary[short_name] = {"status": "no_files", "rows": 0}
            continue
        all_rows = []
        for rel, fsize in files:
            url = f"{CDN_BASE}/{tpath}/{rel}"
            try:
                df = query_parquet_for_source(url, SOURCE_ID, sess)
                if df is not None and len(df) > 0:
                    all_rows.append(df)
            except Exception as e:
                print(f"  [{short_name}] Error reading {rel}: {e}")
        if all_rows:
            out_df = pd.concat(all_rows, ignore_index=True)
            pq_out = os.path.join(OUT_DIR, f"{short_name}.parquet")
            out_df.to_parquet(pq_out, index=False)
            print(f"[{short_name}] FOUND {len(out_df)} rows, {len(out_df.columns)} cols -> {pq_out}")
            summary[short_name] = {"status": "found", "rows": len(out_df), "cols": list(out_df.columns)}
        else:
            print(f"[{short_name}] 0 rows (searched {len(files)} file(s))")
            summary[short_name] = {"status": "empty", "rows": 0}

    with open(os.path.join(OUT_DIR, "fetch_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Done! Summary saved.")


if __name__ == "__main__":
    main()
