#!/usr/bin/env python3
"""Audit W0..W3 rounds (legacy medians and ten-run means) offline."""
import argparse
from pathlib import Path

from check_hllc_group import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    parser.add_argument("--profiles", action="store_true")
    args = parser.parse_args()
    audit(args.round, args.profiles, weno=True)


if __name__ == "__main__":
    main()
