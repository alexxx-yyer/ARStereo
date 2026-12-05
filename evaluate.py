#!/usr/bin/env python3
"""ARStereo evaluation entry point.

    python evaluate.py --bench standard     --models arstereo [--datasets eth3d kitti2015 ...]
    python evaluate.py --bench booster      --models arstereo

All other arguments are passed to the chosen benchmark; see
`python evaluate.py --bench <name> --help`.
"""
import argparse
import importlib
import sys

BENCHES = {
    "standard": "arstereo.eval.bench_standard",          # Middlebury / ETH3D / KITTI / DrivingStereo / Booster
    "booster": "arstereo.eval.bench_booster",            # Booster: transparent / non-transparent regions, per class
}


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--bench", choices=BENCHES, default="standard")
    args, rest = p.parse_known_args()
    sys.argv = [f"evaluate.py --bench {args.bench}"] + rest
    importlib.import_module(BENCHES[args.bench]).main()


if __name__ == "__main__":
    main()
