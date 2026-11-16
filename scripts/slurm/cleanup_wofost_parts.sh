#!/bin/bash
# After a chunked WOFOST run and its merge: keep only the final table, the merged manifest and the columns json; delete the chunk folders (season and soil
# archives, per-chunk tables). Deletes nothing unless the final table's row count equals the sum of the chunks' rows. Submitted by submit_wofost_run.sh with
# CLEAN_PARTS=1 (dependency: the merge); or by hand:  sbatch --partition=rome --cpus-per-task=2 --mem=16G --time=00:30:00 --wrap="bash scripts/slurm/cleanup_wofost_parts.sh <RAW>"
set -euo pipefail
RAW=${1:?run folder (RAW)}
cd ${REPO:-/gpfs/home2/vnedungadi/tnp-crop}
uv run python - "$RAW" <<'PY'
import glob, os, shutil, sys

import pyarrow.parquet as pq

raw = sys.argv[1]
final = f"{raw}/processed/wofost_maize_daily.parquet"
for need in (final, f"{raw}/processed/wofost_maize_daily_columns.json", f"{raw}/dataset_manifest.csv"):
    assert os.path.exists(need), f"missing {need}: nothing deleted"
n_final = pq.ParquetFile(final).metadata.num_rows
parts = sorted(glob.glob(f"{raw}/part_*"))
n_parts = sum(pq.ParquetFile(f"{p}/processed/wofost_maize_daily.parquet").metadata.num_rows for p in parts)
print(f"final table {n_final} rows, chunks {n_parts} rows in {len(parts)} folders")
assert n_final > 0 and n_final == n_parts, "row counts differ: nothing deleted"
freed = sum(os.path.getsize(os.path.join(d, f)) for p in parts for d, _, fs in os.walk(p) for f in fs)
for p in parts:
    shutil.rmtree(p)
print(f"deleted {len(parts)} chunk folders ({freed / 1e9:.1f} GB); kept {sorted(os.listdir(raw))}")
PY
