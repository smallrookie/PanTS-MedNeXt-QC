"""Export selected structures from a full PanTS label prediction."""


def export_masks(prediction, output, definitions):
    import nibabel as nib
    import numpy as np

    source = nib.load(prediction)
    data = np.asanyarray(source.dataobj)
    labels = {name: value if isinstance(value, list) else [value] for name, value in definitions.items()}

    def save(array, path):
        header = source.header.copy()
        header.set_data_dtype(array.dtype)
        image = source.__class__(array, source.affine, header)
        image.set_qform(*source.get_qform(coded=True))
        image.set_sform(*source.get_sform(coded=True))
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(image, path)

    retained = sorted({value for values in labels.values() for value in values})
    save(np.where(np.isin(data, retained), data, 0), output / prediction.name)
    masks = {}
    for name, values in labels.items():
        path = output / "masks" / name / prediction.name
        save(np.isin(data, values).astype(np.uint8), path)
        masks[name] = str(path)
    return masks
