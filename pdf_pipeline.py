from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Dict, List, Tuple, Optional

try:
    import pymupdf as fitz
except ImportError:
    import fitz


TOPICS: Dict[str, dict] = {
    "course_overview": {
        "label": "Course Overview & Prerequisites",
        "keywords": [
            "course overview", "course description", "catalog description", "course information",
            "prerequisite", "prerequisites", "co-requisite", "corequisite", "recommended background",
            "prior knowledge", "course title", "course number", "credit hours", "credits"
        ],
        "patterns": [r"\bprerequisites?\b", r"\brecommended (?:background|preparation|knowledge)\b"],
    },
    "learning_objectives": {
        "label": "Learning Objectives & Outcomes",
        "keywords": [
            "learning objectives", "course objectives", "learning outcomes", "course outcomes",
            "student learning outcomes", "objectives", "outcomes", "goals", "competencies",
            "skills you will learn", "what you will learn", "by the end of this course"
        ],
        "patterns": [
            r"students? will be able to", r"upon (?:successful )?completion",
            r"by the end of (?:this|the) course",
            r"learners? will (?:be able to|demonstrate|understand|apply|analyze|create)",
        ],
    },
    "course_materials": {
        "label": "Textbooks & Course Materials",
        "keywords": [
            "textbook", "textbooks", "required text", "required textbook", "recommended text",
            "course materials", "required materials", "reading materials", "readings", "isbn",
            "edition", "open educational resource", "oer", "reference material",
            "supplemental materials", "supplementary materials"
        ],
        "patterns": [
            r"\bisbn(?:-1[03])?\b", r"\b\d+(?:st|nd|rd|th) edition\b",
            r"(?:required|recommended) (?:text|book|reading|materials?)",
        ],
    },
    "technology": {
        "label": "Technology, Programming Languages & Software",
        "keywords": [
            "required software", "software requirements", "technology requirements", "technical requirements",
            "computer requirements", "system requirements", "programming language", "coding language",
            "development environment", "toolchain", "ide", "compiler", "interpreter", "runtime", "sdk", "jdk",
            "environment setup", "installation", "browser requirements", "laptop requirements",
            "python", "java", "javascript", "typescript", "c++", "c#", "ruby", "swift", "kotlin", "rust",
            "matlab", "rstudio", "sql", "eclipse", "intellij", "visual studio", "vs code", "vscode",
            "jupyter", "git", "github"
        ],
        "patterns": [
            r"\b(?:python|java|javascript|typescript|ruby|swift|kotlin|rust|scala|julia|matlab|sql)\b",
            r"\bc\+\+\b", r"\bc#\b", r"\b(?:ide|compiler|interpreter|sdk|jdk|runtime)\b",
        ],
    },
    "grading": {
        "label": "Grading Scheme & Assessment Weights",
        "keywords": [
            "grading", "grading scheme", "grade distribution", "grade scale", "assessment", "assessments",
            "evaluation", "projects", "assignments", "homework", "labs", "quizzes", "quiz", "midterm",
            "exam", "final exam", "percentage", "percent", "%", "points", "weight", "weights", "weighted"
        ],
        "patterns": [r"\b\d+(?:\.\d+)?\s*%", r"\b(?:points?|pts?)\b"],
    },
    "late_submission": {
        "label": "Late Work, Deadlines & Submission Rules",
        "keywords": [
            "late submission", "late submissions", "late work", "late assignment", "late assignments", "deadline",
            "deadlines", "due date", "due dates", "submitted late", "after the deadline", "late penalty",
            "late penalties", "deduction", "extension", "extensions", "grace period", "no submissions", "cutoff",
            "submission window", "missed deadline"
        ],
        "patterns": [
            r"submitted? .* after .* due", r"after .* deadline", r"late .* (?:penalty|deduction|credit)",
            r"\bdue (?:on|by|date)\b",
        ],
    },
    "academic_integrity": {
        "label": "Academic Integrity & Collaboration Rules",
        "keywords": [
            "academic integrity", "academic honesty", "academic dishonesty", "honor code", "plagiarism",
            "collaboration", "collaborate", "copied", "copying", "cheating", "original work",
            "unauthorized assistance", "violation", "integrity", "citation", "attribution", "generative ai",
            "artificial intelligence", "chatgpt", "ai policy"
        ],
        "patterns": [r"\b(?:plagiaris[em]|cheating|collaboration)\b", r"\b(?:generative ai|artificial intelligence|chatgpt)\b"],
    },
    "attendance": {
        "label": "Attendance & Participation Policy",
        "keywords": [
            "attendance", "participation", "absence", "absences", "class participation", "lecture attendance",
            "lab attendance", "mandatory attendance", "required attendance", "participation grade", "clicker", "iclicker"
        ],
        "patterns": [r"\babsen(?:ce|ces|t)\b"],
    },
    "schedule": {
        "label": "Course Schedule & Important Dates",
        "keywords": [
            "course schedule", "class schedule", "weekly schedule", "tentative schedule", "calendar", "course calendar",
            "important dates", "key dates", "weekly topics", "week 1", "week 2", "exam date", "project due",
            "assignment due", "semester schedule", "date | topic", "week | topic", "date | subject", "week | subject",
            "topic | reading", "topic | readings", "topic | assignment", "topic | assignments", "date | lecture",
            "week | module", "class date", "reading assignment"
        ],
        "patterns": [
            r"\bweek\s*\d+\b", r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
            r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}\b",
            r"\b(?:date|week)\s*\|\s*(?:topic|subject|module|lecture)\b",
            r"\btopic\s*\|\s*(?:reading|readings|assignment|assignments|chapter)\b",
        ],
    },
    "support_accommodations": {
        "label": "Student Support & Accommodations",
        "keywords": [
            "accommodations", "accommodation", "accessibility", "disability", "disabilities", "student support",
            "academic support", "tutoring", "office hours", "learning center", "counseling", "student services",
            "accessibility services", "disability services"
        ],
        "patterns": [r"students? with disabilities", r"reasonable accommodations?"],
    },
}

OTHER_TOPIC_ID = "other"
OTHER_TOPIC_LABEL = "Other Syllabus Information"


@dataclass
class Block:
    page: int
    block_index: int
    bbox: List[float]
    text: str
    source_type: str
    font_size: float = 0.0
    bold_fraction: float = 0.0


@dataclass
class ProcessedDocument:
    document_id: str
    filename: str
    page_sizes: List[Tuple[float, float]]
    rendered_pages: List[str]
    sections: List[dict]
    coverage: dict


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _score_text(text: str, spec: dict) -> float:
    t = _norm(text)
    if not t:
        return 0.0
    score = 0.0
    hits = 0
    for kw in spec.get("keywords", []):
        k = _norm(kw)
        if k and k in t:
            hits += 1
            score += 3.0 if len(k.split()) >= 3 else (2.0 if " " in k else 1.0)
    for pattern in spec.get("patterns", []):
        if re.search(pattern, t, flags=re.IGNORECASE):
            score += 2.5
    if hits >= 2:
        score *= 1.15
    return score


def _classify(text: str) -> Tuple[str, str, float, float]:
    scored = []
    for topic_id, spec in TOPICS.items():
        score = _score_text(text, spec)
        if score > 0:
            scored.append((score, topic_id, spec["label"]))
    if not scored:
        return OTHER_TOPIC_ID, OTHER_TOPIC_LABEL, 0.0, 0.0
    scored.sort(reverse=True)
    score, topic_id, label = scored[0]
    confidence = min(0.99, score / (score + 4.0))
    # Weak one-word hits are not enough to force a category.
    if score < 1.8:
        return OTHER_TOPIC_ID, OTHER_TOPIC_LABEL, score, confidence
    return topic_id, label, round(score, 3), round(confidence, 3)


def _clean_cell(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _table_to_text(rows) -> str:
    rendered = []
    for row in rows or []:
        cells = [_clean_cell(c) for c in row]
        if any(cells):
            rendered.append(" | ".join(cells))
    return "\n".join(rendered).strip()


def _usable_table(rows) -> bool:
    cleaned = [[_clean_cell(c) for c in row] for row in (rows or [])]
    nonempty = [row for row in cleaned if any(row)]
    return len(nonempty) >= 2 and max((len(row) for row in nonempty), default=0) >= 2


def _bbox_intersection_ratio(a, b) -> float:
    ax0, ay0, ax1, ay1 = [float(v) for v in a]
    bx0, by0, bx1, by1 = [float(v) for v in b]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    return inter / area


def _union_bbox(boxes: List[List[float]]) -> List[float]:
    return [
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    ]


def _extract_tables(page, page_idx: int) -> List[Block]:
    candidates: List[Block] = []
    for strategy in ("lines", "text"):
        try:
            finder = page.find_tables(strategy=strategy)
            tables = getattr(finder, "tables", []) or []
        except Exception:
            continue
        for i, table in enumerate(tables):
            try:
                rows = table.extract()
            except Exception:
                continue
            if not _usable_table(rows):
                continue
            text = _table_to_text(rows)
            bbox = list(map(float, getattr(table, "bbox", ())))
            if not text or len(bbox) != 4:
                continue
            block = Block(page_idx, i, bbox, text, "table")
            # De-duplicate text-strategy rediscoveries of bordered tables.
            if any(_bbox_intersection_ratio(block.bbox, old.bbox) > 0.7 for old in candidates):
                continue
            candidates.append(block)
    return candidates


def _extract_text_blocks(page, page_idx: int, table_blocks: List[Block]) -> List[Block]:
    data = page.get_text("dict")
    output: List[Block] = []
    block_index = 0
    for raw in data.get("blocks", []):
        if raw.get("type") != 0:
            continue
        lines = raw.get("lines", [])
        texts, sizes, bolds = [], [], []
        for line in lines:
            line_parts = []
            for span in line.get("spans", []):
                txt = span.get("text", "")
                if txt:
                    line_parts.append(txt)
                    sizes.append(float(span.get("size", 0.0) or 0.0))
                    font = str(span.get("font", "")).lower()
                    flags = int(span.get("flags", 0) or 0)
                    bolds.append(1.0 if ("bold" in font or flags & 16) else 0.0)
            if line_parts:
                texts.append(" ".join(line_parts))
        text = "\n".join(texts).strip()
        bbox = list(map(float, raw.get("bbox", (0, 0, 0, 0))))
        if not text or len(bbox) != 4:
            continue
        # Table text is separately reconstructed with row/column structure.
        if any(_bbox_intersection_ratio(bbox, t.bbox) > 0.45 for t in table_blocks):
            continue
        output.append(Block(
            page_idx, block_index, bbox, text, "text",
            max(sizes) if sizes else 0.0,
            (sum(bolds) / len(bolds)) if bolds else 0.0,
        ))
        block_index += 1
    return output


def _heading_like(block: Block, baseline_font: float) -> bool:
    if block.source_type != "text":
        return False
    text = _norm(block.text)
    words = text.split()
    if not words or len(words) > 22:
        return False
    large = block.font_size >= max(10.5, baseline_font * 1.12)
    bold = block.bold_fraction >= 0.45
    heading_phrase = any(
        phrase in text for phrase in (
            "course description", "learning objective", "learning outcome", "textbook", "required material",
            "grading", "grade", "attendance", "academic integrity", "academic honesty", "late work", "late submission",
            "schedule", "calendar", "accommodation", "disability", "office hours", "software", "technology",
            "prerequisite", "course policies", "policies", "assessment", "assignments", "exams"
        )
    )
    punctuation_body = text.endswith((".", ",", ";")) and len(words) > 8
    return (large or bold or heading_phrase) and not punctuation_body


def _make_section(page_idx: int, ordinal: int, blocks: List[Block], heading: Optional[str] = None) -> dict:
    text = "\n\n".join(b.text.strip() for b in blocks if b.text.strip()).strip()
    bbox = _union_bbox([b.bbox for b in blocks])
    topic_id, topic_label, score, confidence = _classify(text)
    anchor_text = heading.strip() if heading else blocks[0].text.strip()
    if len(anchor_text) > 220:
        anchor_text = anchor_text[:217] + "..."
    return {
        "section_id": f"p{page_idx + 1}_s{ordinal}",
        "page": page_idx,
        "bbox": bbox,
        "anchor_text": anchor_text,
        "source_text": text,
        "context_text": text,
        "source_type": "table" if all(b.source_type == "table" for b in blocks) else "text",
        "topic_id": topic_id,
        "topic_label": topic_label,
        "score": score,
        "confidence": confidence,
    }


def _segment_page(page_idx: int, text_blocks: List[Block], table_blocks: List[Block]) -> List[dict]:
    if not text_blocks and not table_blocks:
        return []

    sizes = [b.font_size for b in text_blocks if b.font_size > 0]
    baseline = median(sizes) if sizes else 11.0
    items = sorted(text_blocks + table_blocks, key=lambda b: (b.bbox[1], b.bbox[0]))

    sections: List[dict] = []
    current: List[Block] = []
    current_heading: Optional[str] = None
    ordinal = 1

    def flush():
        nonlocal current, current_heading, ordinal
        if not current:
            return
        # Ignore tiny isolated page furniture unless it is a table or clearly meaningful.
        joined = " ".join(b.text for b in current).strip()
        if len(joined) >= 30 or any(b.source_type == "table" for b in current):
            sections.append(_make_section(page_idx, ordinal, current, current_heading))
            ordinal += 1
        current = []
        current_heading = None

    for block in items:
        if block.source_type == "table":
            flush()
            sections.append(_make_section(page_idx, ordinal, [block], heading="Table"))
            ordinal += 1
            continue

        is_heading = _heading_like(block, baseline)
        if is_heading:
            flush()
            current = [block]
            current_heading = block.text.strip()
            continue

        if not current:
            current = [block]
        else:
            # Keep sections readable for local models; split very large unheaded runs.
            prospective = "\n\n".join(b.text for b in current + [block])
            if len(prospective) > 2200:
                flush()
                current = [block]
            else:
                current.append(block)
    flush()
    return sections


def _render_page(page, output_path: Path):
    pix = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
    pix.save(str(output_path))


def process_pdf(pdf_path: Path, render_root: Path) -> ProcessedDocument:
    document_id = uuid.uuid4().hex[:12]
    render_dir = render_root / document_id
    render_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    page_sizes: List[Tuple[float, float]] = []
    rendered_pages: List[str] = []
    sections: List[dict] = []
    page_details = []
    table_count = 0

    for page_idx, page in enumerate(doc):
        rect = page.rect
        page_sizes.append((float(rect.width), float(rect.height)))
        render_path = render_dir / f"page_{page_idx + 1}.png"
        _render_page(page, render_path)
        rendered_pages.append(str(render_path))

        tables = _extract_tables(page, page_idx)
        text_blocks = _extract_text_blocks(page, page_idx, tables)
        page_sections = _segment_page(page_idx, text_blocks, tables)
        sections.extend(page_sections)
        table_count += len(tables)

        raw_text = page.get_text("text").strip()
        needs_ocr = len(raw_text) < 20 and not tables
        page_details.append({
            "page": page_idx,
            "status": "needs_ocr" if needs_ocr else ("scanned" if page_sections else "no_sections"),
            "text_blocks": len(text_blocks),
            "tables": len(tables),
            "sections": len(page_sections),
            "labels": [s["topic_label"] for s in page_sections],
        })

    classified = sum(1 for s in sections if s["topic_id"] != OTHER_TOPIC_ID)
    unclassified = len(sections) - classified
    pages_with_sections = sum(1 for p in page_details if p["sections"] > 0)
    pages_needing_ocr = [p["page"] for p in page_details if p["status"] == "needs_ocr"]

    coverage = {
        "pages_total": len(doc),
        "pages_scanned": len(page_details),
        "pages_with_sections": pages_with_sections,
        "pages_needing_ocr": pages_needing_ocr,
        "tables_detected": table_count,
        "sections_detected": len(sections),
        "classified_sections": classified,
        "unclassified_sections": unclassified,
        "page_details": page_details,
    }
    doc.close()

    return ProcessedDocument(
        document_id=document_id,
        filename=pdf_path.name,
        page_sizes=page_sizes,
        rendered_pages=rendered_pages,
        sections=sections,
        coverage=coverage,
    )
