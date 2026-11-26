#!/usr/bin/env python3
"""Organize the PanTS training and test sets as an nnU-Net raw dataset using symbolic links.

ImageTr/<case>/ct.nii.gz -> imagesTr/<case>_0000.nii.gz
LabelTr/<case>/combined_labels.nii.gz -> labelsTr/<case>.nii.gz
ImageTe and LabelTe map to imagesTs and labelsTs in the same way.
The links preserve voxel data, spatial metadata, and label values.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def convert(source: Path, output: Path, dataset_template: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    links = []
    counts = {}
    identifiers = {}
    for split, suffix in (("Tr", "Tr"), ("Te", "Ts")):
        image_dir, label_dir = source / f"Image{split}", source / f"Label{split}"
        for directory in (image_dir, label_dir):
            if not directory.is_dir():
                raise FileNotFoundError(directory)
        images = {p.name for p in image_dir.glob("PanTS_*") if p.is_dir()}
        labels = {p.name for p in label_dir.glob("PanTS_*") if p.is_dir()}
        if not images or images != labels:
            raise ValueError(
                f"The {split} split has no cases or mismatched image and label IDs. "
                f"Missing labels: {sorted(images - labels)[:5]}. Missing images: {sorted(labels - images)[:5]}."
            )
        identifiers[split] = images
        counts[split] = len(images)
        for case in sorted(images):
            links.extend((
                (image_dir / case / "ct.nii.gz", output / f"images{suffix}" / f"{case}_0000.nii.gz"),
                (label_dir / case / "combined_labels.nii.gz", output / f"labels{suffix}" / f"{case}.nii.gz"),
            ))
    if identifiers["Tr"] & identifiers["Te"]:
        raise ValueError("The training and test sets contain overlapping case IDs.")

    # Reuse validated spatial metadata corrections recorded in the manifest.
    override_dir = output / "header_overrides"
    manifest_path = override_dir / "manifest.json"
    overrides = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for index, (target, link) in enumerate(links):
        entry = overrides.get(link.relative_to(output).as_posix())
        if entry is not None:
            corrected = Path(entry["corrected"]).resolve()
            if Path(entry["source"]).resolve() != target.resolve() or not corrected.is_relative_to(override_dir):
                raise ValueError(f"The spatial metadata correction does not match the source for {link}.")
            links[index] = (corrected, link)

    metadata = json.loads(dataset_template.read_text())
    metadata["numTraining"] = counts["Tr"]
    metadata_path = output / "dataset.json"
    # Check for conflicting links and files before creating any outputs.
    for target, link in links:
        if not target.is_file():
            raise FileNotFoundError(target)
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise FileExistsError(f"The symbolic link at {link} points to a different file.")
        elif link.exists():
            raise FileExistsError(link)
    for name in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        directory = output / name
        if directory.exists():
            expected = {link.name for _, link in links if link.parent == directory}
            unexpected = {p.name for p in directory.iterdir()} - expected
            if unexpected:
                raise FileExistsError(f"Unexpected entries in {directory}: {sorted(unexpected)[:5]}")
    if metadata_path.is_symlink():
        raise FileExistsError(f"Use a regular file for dataset.json at {metadata_path}.")
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise FileExistsError(f"The existing dataset.json at {metadata_path} has different contents.")

    created = 0
    for target, link in links:
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(target)
            created += 1
    if not metadata_path.exists():
        metadata_path.write_text(json.dumps(metadata, indent=4, ensure_ascii=False) + "\n")
    return {"source": str(source), "dataset": str(output), "training_cases": counts["Tr"],
            "test_cases": counts["Te"], "created_links": created, "total_links": len(links)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Path to the PanTS dataset root containing ImageTr, LabelTr, ImageTe, and LabelTe.")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/nnunet/nnUNet_raw/Dataset003_PanTS_regions")
    parser.add_argument("--dataset-template", type=Path, default=ROOT / "models/MedNeXtLK3/dataset.json",
                        help="Original PanTS region labels and image reader/writer settings. "
                             "numTraining is set from the actual case count.")
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output, args.dataset_template), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
