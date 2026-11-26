"""Report section splitting: the LLM proposes verbatim spans, rules only verify them and serve as the fallback."""

import re

SECTION_HEADING = re.compile(r"^[ \t]*(findings|impression|addendum)[ \t]*(?::[ \t]*|$)", re.I | re.M)


def normalize(text):
    return " ".join((text or "").split())


def rule_sections(text):
    """Split by headings; used as the fallback and as the baseline the LLM split is checked against."""
    headings = list(SECTION_HEADING.finditer(text))
    sections = {"findings": "", "impression": ""}
    for index, heading in enumerate(headings):
        name = heading[1].casefold()
        if name in sections and not sections[name]:
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            sections[name] = text[heading.end():end].strip()
    return sections


def resolve_sections(proposed, text):
    """Accept the LLM spans only if each is a verbatim substring and none drops text the headings show exists."""
    baseline = rule_sections(text)
    if proposed is not None:
        spans = {"findings": proposed.findings, "impression": proposed.impression}
        haystack = normalize(text)
        verbatim = all(normalize(span) in haystack for span in spans.values())
        dropped = any(baseline[name] and not spans[name].strip() for name in spans)
        if verbatim and not dropped:
            return {**{name: span.strip() for name, span in spans.items()}, "method": "llm_verbatim"}
    return {**baseline, "method": "rule_fallback"}
