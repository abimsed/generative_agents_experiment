from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List

PERSONAS = ["Abi", "Tim"]


def clean_json_response(raw_text: str) -> dict:
    text = raw_text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start_idx, end_idx = text.find("{"), text.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        text = text[start_idx:end_idx + 1]
    try:
        return json.loads(text, strict=False)
    except Exception:
        sanitized = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)
        try:
            return json.loads(sanitized, strict=False)
        except Exception:
            return {
                "internal_monologue": raw_text[:220],
                "perceived_concerns": "Failed to parse structured JSON response.",
                "confidence_to_succeed": "Uncertain",
                "immediate_next_step": "Seek clarification",
            }


def build_student_reading_prompt(persona, section_name: str, section_content: str, prior_reactions: List[str]) -> str:
    core_beliefs = []
    if hasattr(persona, "a_mem") and hasattr(persona.a_mem, "seq_thought"):
        for node in persona.a_mem.seq_thought:
            core_beliefs.append(f"- {node.description}")
    baseline = "\n".join(core_beliefs) if core_beliefs else f"- {persona.scratch.innate}\n- {persona.scratch.learned}"
    context = (
        "\n".join(f"- {r}" for r in prior_reactions[-3:])
        if prior_reactions else "Just opened the syllabus document for the first time."
    )
    return f"""You are simulating student '{persona.name}' who has just enrolled in a course and is reading through the syllabus before the first day of class.

### FOUNDATIONAL COGNITIVE BELIEFS & HABITS (FROM MEMORY):
{baseline}

### PREVIOUS THOUGHTS FROM EARLIER SECTIONS OF THIS SYLLABUS:
{context}

### CURRENT SYLLABUS SECTION BEING READ:
[{section_name}]
{section_content}

### INSTRUCTIONS:
React only to the syllabus section above. Do not invent policies, requirements, dates, or facts that are not present in this section.
Express your genuine internal reaction as {persona.name}. What concerns, doubts, expectations, or red flags do you see, if any? How does this exact section affect your confidence about succeeding in the course?

Respond strictly in valid JSON:
{{
  "internal_monologue": "Candid first-person stream of thought grounded in this exact section",
  "perceived_concerns": "Specific concern from this section, or 'None' if there is no meaningful concern",
  "confidence_to_succeed": "High / Moderate / Low / Discouraged",
  "immediate_next_step": "What you plan to do after reading this exact section"
}}"""


class TwoAgentRunner:
    def __init__(self):
        self.mock = os.environ.get("MOCK_AGENTS", "0") == "1"
        self.root = os.environ.get("GENERATIVE_AGENTS_ROOT", "")
        self.storage_base = os.environ.get("PERSONA_STORAGE_BASE", "")
        self.personas: Dict[str, object] = {}
        self.memories: Dict[str, List[str]] = {name: [] for name in PERSONAS}
        if not self.mock:
            if not self.root or not self.storage_base:
                raise RuntimeError("Set GENERATIVE_AGENTS_ROOT and PERSONA_STORAGE_BASE, or set MOCK_AGENTS=1 for UI testing.")
            if self.root not in sys.path:
                sys.path.insert(0, self.root)
            from persona.persona import Persona
            from persona.prompt_template.gpt_structure import GPT_request
            self.Persona = Persona
            self.GPT_request = GPT_request
            for name in PERSONAS:
                folder = os.path.join(self.storage_base, name)
                if not os.path.exists(folder):
                    raise FileNotFoundError(f"Persona folder not found: {folder}")
                self.personas[name] = Persona(name, folder)

    def reset(self):
        self.memories = {name: [] for name in PERSONAS}

    def _mock_output(self, name: str, label: str, content: str) -> dict:
        low = content.lower()
        if "late" in low or "deadline" in low or "penalty" in low:
            confidence = "Low" if name == "Abi" else "Moderate"
            concern = "The deadline consequences in this passage feel significant."
            action = "Record the deadline and plan to finish early."
        elif any(x in low for x in ["software", "python", "java", "javascript", "c++", "matlab", "ide", "compiler"]):
            confidence = "Moderate" if name == "Abi" else "High"
            concern = "The setup requirements in this passage need to be checked carefully."
            action = "Verify the required tools before class."
        else:
            confidence = "Moderate"
            concern = "I need to understand how this information affects my workload."
            action = "Make a note and continue reading."
        return {
            "internal_monologue": f"As {name}, I am reacting to this specific {label.lower()} passage and thinking about what it means for me.",
            "perceived_concerns": concern,
            "confidence_to_succeed": confidence,
            "immediate_next_step": action,
        }

    def run_section(self, section: dict) -> Dict[str, dict]:
        evaluations = {}
        label = section["topic_label"]
        content = section["source_text"]
        for name in PERSONAS:
            if self.mock:
                output = self._mock_output(name, label, content)
            else:
                prompt = build_student_reading_prompt(self.personas[name], label, content, self.memories[name])
                output = clean_json_response(self.GPT_request(prompt))
            memory = (
                f"Read page {section['page'] + 1}, '{label}': Felt {output.get('confidence_to_succeed')}. "
                f"Thought: '{str(output.get('internal_monologue', ''))[:100]}'."
            )
            self.memories[name].append(memory)
            evaluations[name] = output
        return evaluations

    def run_document(self, sections: List[dict]) -> List[dict]:
        self.reset()
        results = []
        # Sections already arrive in document reading order.
        for section in sections:
            item = dict(section)
            item["evaluations"] = self.run_section(section)
            results.append(item)
        return results
