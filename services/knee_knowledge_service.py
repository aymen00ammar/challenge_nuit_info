"""
knee_knowledge_service.py
-------------------------
Loads and selectively retrieves grounded sections from
data/knee_prosthesis_reference.md so both live Ollama responses and
offline fallback explanations stay realistic, logical, and technically accurate.
"""

import os
from typing import Dict, List, Tuple

from src.config import DATA_DIR

REFERENCE_DOC_PATH = os.path.join(DATA_DIR, "knee_prosthesis_reference.md")

_CACHED_SECTIONS: List[Dict[str, str]] = []


def load_reference_sections() -> List[Dict[str, str]]:
    """Parse data/knee_prosthesis_reference.md into titled sections (cached)."""
    global _CACHED_SECTIONS
    if _CACHED_SECTIONS:
        return _CACHED_SECTIONS

    if not os.path.exists(REFERENCE_DOC_PATH):
        return []

    with open(REFERENCE_DOC_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    sections: List[Dict[str, str]] = []
    current_title = ""
    current_lines: List[str] = []

    for line in text.splitlines():
        if line.startswith("## "):
            if current_title and current_lines:
                sections.append({
                    "title": current_title,
                    "body": "\n".join(current_lines).strip(),
                })
            current_title = line.replace("## ", "").strip()
            current_lines = []
        elif current_title:
            current_lines.append(line)

    if current_title and current_lines:
        sections.append({
            "title": current_title,
            "body": "\n".join(current_lines).strip(),
        })

    _CACHED_SECTIONS = sections
    return sections


def retrieve_reference_sections(user_message: str, max_sections: int = 2) -> Tuple[str, List[str]]:
    """
    Retrieve only the 1-2 most relevant sections from the Knee Prosthesis
    Reference Document for the user's question.
    Returns (formatted_reference_block, matched_section_titles).
    """
    sections = load_reference_sections()
    if not sections:
        return "", []

    q = (user_message or "").lower()

    # Score each section by domain keywords
    keyword_map = {
        0: ["function", "work", "how does", "jow does", "biomech", "stance", "swing", "flexion", "extension", "buckle", "prosthe", "prothèse"],
        1: ["mechanical", "microprocessor", "mpk", "lstm", "evolution", "evolv", "compare", "difference", "smart knee", "2006", "2026"],
        2: ["sensor", "capteur", "imu", "gyroscope", "accelerometer", "emg", "load cell", "pid", "motor", "moteur", "voltage", "actuator", "control"],
        3: ["stair", "escalier", "slope", "ramp", "pente", "terrain", "sport", "run", "walk", "mode", "lente", "stumble"],
        4: ["socket", "liner", "material", "carbon", "titanium", "weight", "poids", "osseointegration", "waterproof", "rain", "battery", "maintenance"],
        5: ["2046", "future", "limitation", "guarantee", "exact", "timeline", "past", "history"],
    }

    scored: List[Tuple[int, Dict[str, str]]] = []
    for idx, sec in enumerate(sections):
        kws = keyword_map.get(idx, [])
        score = sum(1 for kw in kws if kw in q)
        if score > 0:
            scored.append((score, sec))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen = [item[1] for item in scored[:max_sections]]

    # Default to Core Biomechanics (#0) when user asks a general Smart Knee question
    if not chosen:
        chosen = [sections[0]]

    lines = ["[GROUNDED REFERENCE DOCUMENT: data/knee_prosthesis_reference.md]"]
    titles: List[str] = []
    for sec in chosen:
        titles.append(sec["title"])
        lines.append(f"## {sec['title']}\n{sec['body']}")
    lines.append("[Use these verified prosthetic-knee facts to ground your answer accurately.]")

    return "\n\n".join(lines) + "\n\n", titles
