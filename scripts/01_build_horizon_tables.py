"""Build per-horizon modeling tables from shared flashdry data.

Usage:
    python scripts/01_build_horizon_tables.py --all
    python scripts/01_build_horizon_tables.py --horizon 212
"""
import argparse
import sys

from yieldcast.data_io import PROCESSED, horizon_table_path
from yieldcast.features import build_horizon_table
from yieldcast.horizons import HORIZONS


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=None,
                   help="DOY cutoff. Omit + use --all for all horizons.")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()

    if args.all:
        targets = list(HORIZONS.values())
    elif args.horizon is not None:
        targets = [args.horizon]
    else:
        p.error("pass --all or --horizon DOY")

    PROCESSED.mkdir(parents=True, exist_ok=True)

    for doy in targets:
        out = horizon_table_path(doy)
        print(f"[{doy}] building modeling table → {out.name}")
        df = build_horizon_table(doy)
        df.to_parquet(out, index=False)
        print(f"[{doy}] rows={len(df):,} cols={df.shape[1]} "
              f"years={sorted(df.year.unique())} "
              f"states={sorted(df.STATEFP.unique())}")
        nulls = df.isna().sum()
        nz = nulls[nulls > 0]
        if len(nz):
            print(f"[{doy}] null counts:")
            for k, v in nz.items():
                print(f"    {k}: {v}")
        else:
            print(f"[{doy}] no nulls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
