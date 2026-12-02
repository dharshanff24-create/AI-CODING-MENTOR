"""Concept learning module providing search, filtering, and detail retrieval."""

from typing import Any, Dict, List, Optional

import config
from modules.storage import read_json


def load_concepts() -> List[Dict[str, Any]]:
    """Load all programming concepts sorted by curriculum order."""
    concepts = read_json(config.CONCEPTS_FILE, default=[])
    return sorted(concepts, key=lambda item: item.get("order", 999))


def get_concept_by_id(concept_id: str) -> Optional[Dict[str, Any]]:
    """Return a single concept matching its slug ID, or None."""
    for concept in load_concepts():
        if concept.get("id") == concept_id:
            return concept
    return None


def filter_concepts(
    query: str = "",
    category: str = "All",
    difficulty: str = "All",
) -> List[Dict[str, Any]]:
    """Filter concepts by search query, category, and difficulty level."""
    concepts = load_concepts()
    q = (query or "").strip().lower()
    cat = (category or "All").strip()
    diff = (difficulty or "All").strip()

    filtered = []
    for concept in concepts:
        if cat != "All" and concept.get("category") != cat:
            continue
        if diff != "All" and concept.get("difficulty") != diff:
            continue
        if q:
            haystack = " ".join([
                concept.get("title", ""),
                concept.get("category", ""),
                concept.get("simple_explanation", ""),
                concept.get("syntax", ""),
            ]).lower()
            if q not in haystack:
                continue
        filtered.append(concept)
    return filtered


def get_concept_metadata() -> Dict[str, List[str]]:
    """Return distinct categories and difficulty levels for UI filters."""
    concepts = load_concepts()
    categories = sorted({c.get("category", "General") for c in concepts})
    difficulties = ["Beginner", "Intermediate", "Advanced"]
    return {"categories": categories, "difficulties": difficulties}
