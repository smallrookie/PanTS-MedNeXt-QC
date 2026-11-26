"""Validate the prepared training data and derive plans for the requested batch size."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def check_validation(directory, plans_path, data_identifier):
    for required in (directory / data_identifier, directory / "gt_segmentations"):
        if not required.is_dir():
            raise SystemExit(f"Missing preprocessed validation data: {required}")
    manifest = json.loads((directory / "manifest.json").read_text())
    for key, source in (("plans_sha256", plans_path), ("dataset_sha256", plans_path.parent / "dataset.json")):
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest[key]:
            raise SystemExit(f"Validation data do not match the current configuration: {directory} ({source})")


def derive_plans(plans, source, destination, name, data_identifier, dry_run):
    destination_plans = destination / f"{name}.json"
    entries = [source / name for name in ("dataset.json", "dataset_fingerprint.json", "gt_segmentations", data_identifier)]
    for entry in entries:
        if not entry.exists():
            raise SystemExit(f"Missing preprocessed input: {entry}")
        link = destination / entry.name
        if link.is_symlink():
            if link.resolve() != entry.resolve():
                raise SystemExit(f"Existing link points to different data: {link}")
        elif link.exists():
            raise SystemExit(f"A file or directory already exists at {link}")
    if destination_plans.is_symlink():
        raise SystemExit(f"The derived plans file cannot be a symbolic link: {destination_plans}")
    if destination_plans.exists() and json.loads(destination_plans.read_text()) != plans:
        raise SystemExit(f"Existing derived plans differ from the current configuration. Check {destination_plans}.")
    if not dry_run:
        destination.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            link = destination / entry.name
            if not link.is_symlink():
                link.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        if not destination_plans.exists():
            destination_plans.write_text(json.dumps(plans, indent=2) + "\n")
    print(f"Derived plans: {destination_plans}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plans", type=Path)
    parser.add_argument("preprocessed_root", type=Path)
    parser.add_argument("plans_name")
    parser.add_argument("num_gpus", type=int)
    parser.add_argument("--batch-per-gpu", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    plans = json.loads(args.plans.read_text())
    config = plans["configurations"]["3d_fullres"]
    data_identifier = config["data_identifier"]
    source = args.plans.parent
    data_dir = source / data_identifier
    if not data_dir.is_dir():
        raise SystemExit(f"Missing preprocessed data directory: {data_dir}")
    print(f"Preprocessed data: {data_dir}")

    validation_dir_raw = os.environ.get("PANTS_VALIDATION_DIR")
    epoch_validation = os.environ.get("PANTS_EPOCH_VALIDATION_DIR")
    validation_dirs = []
    if validation_dir_raw:
        validation_dirs.append(Path(validation_dir_raw))
    if epoch_validation and Path(epoch_validation) not in validation_dirs:
        validation_dirs.append(Path(epoch_validation))
    for directory in validation_dirs:
        check_validation(directory, args.plans, data_identifier)
    epoch_data = Path(epoch_validation) / data_identifier if epoch_validation else data_dir
    print(f"Per-epoch validation data: {epoch_data}")
    if validation_dir_raw:
        print(f"Post-training full-volume validation data: {validation_dir_raw}")

    if args.num_gpus > 1 or args.batch_per_gpu is not None:
        per_gpu = config["batch_size"] if args.batch_per_gpu is None else args.batch_per_gpu
        config["batch_size"] = per_gpu * args.num_gpus
        plans["plans_name"] = args.plans_name
        derive_plans(plans, source, args.preprocessed_root / source.name, args.plans_name, data_identifier, args.dry_run)
    print(f"spacing={config['spacing']}, patch={config['patch_size']}, global_batch={config['batch_size']}, GPUs={args.num_gpus}")


if __name__ == "__main__":
    main()
