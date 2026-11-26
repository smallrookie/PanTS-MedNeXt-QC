"""English segmentation targets shared by the tools and the workflow."""


GROUP_TARGETS = {
    "multi_organ": ["liver", "spleen", "kidney_left", "kidney_right", "pancreas"],
    "lesion": ["pancreatic_lesion"],
    "pancreas_subregions": ["pancreas_head", "pancreas_body", "pancreas_tail"],
}


def mask_dependencies(targets):
    """Include the masks required by lesion and pancreatic subregion analysis."""
    subregions = GROUP_TARGETS["pancreas_subregions"]
    expanded = list(targets)
    if "pancreatic_lesion" in expanded:
        expanded.append("pancreas")
    if set(expanded).intersection(subregions):
        expanded.extend(["pancreas", *subregions])
    return list(dict.fromkeys(expanded))


def normalize_selection(segmentation_groups=None, targets=None):
    """Combine English groups and targets; default to all nine supported targets."""
    supported = [name for group in GROUP_TARGETS.values() for name in group]
    if segmentation_groups is None and targets is None:
        return supported
    groups = [segmentation_groups] if isinstance(segmentation_groups, str) else segmentation_groups or []
    targets = [targets] if isinstance(targets, str) else targets or []
    selected = list(dict.fromkeys([name for group in groups for name in GROUP_TARGETS[group]] + targets))
    return selected


def with_lesion_localization(targets):
    """Whenever lesions are segmented, also segment the pancreas and its subregions so each candidate can be located."""
    targets = list(targets)
    if "pancreatic_lesion" in targets:
        targets.extend(["pancreas", *GROUP_TARGETS["pancreas_subregions"]])
    return list(dict.fromkeys(targets))
