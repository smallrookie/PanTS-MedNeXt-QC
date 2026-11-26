"""Print the pancreatic lesion metrics from an nnU-Net evaluation summary."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args(argv)
    result = json.loads(args.summary.read_text())
    lesion = result["tumor_detection_metrics"]["pancreatic_lesion"]
    print(f'Pancreatic lesion DSC: {result["mean"]["28"]["Dice"]:.2%}')
    print(f'P-sensitivity @ 0.9 spec: {lesion["P-sensitivity@0.9spec"]:.2%}')
    print(f'P-specificity @ 0.9 spec: {lesion["P-specificity@0.9spec"]:.2%}')
    print(f'T-sensitivity: {lesion["T-sensitivity"]:.2%}')
    print(f'AUC: {lesion["AUC"]:.3f}')
    print(f"Detailed metrics: {args.summary}")


if __name__ == "__main__":
    main()
