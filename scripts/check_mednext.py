"""Verify that the selected Python can import MedNeXt."""

import importlib
import sys


if __name__ == "__main__":
    try:
        importlib.import_module("nnunet_mednext")
    except ModuleNotFoundError as exc:
        if exc.name != "nnunet_mednext":
            raise
        sys.exit("The selected Python cannot import nnunet_mednext. Use the configured segmentation environment.")
