# Generative Student Agents — Syllabus Policy Experiments

Research prototype for analyzing how course-syllabus policies may be interpreted by simulated student agents. It includes **help-seeking and classroom AI-policy coding**, a **syllabus PDF viewer**, and a **three-course (A → B → C) memory experiment** using four simulated personas: **Abi, Tim, Alex, and Charlie**.

The system runs locally in Python and uses **Ollama with `qwen3.5:9b`** for live LLM calls. This README is for the repository layout containing `app.py`, `ai_policy_label.py`, `rules/`, and `memory_system/`.

> **Research note:** Agent outputs represent simulated interpretations and intended actions, not observed student behavior. Model-generated policy labels and quotations require human review.

## 1. Requirements

- macOS (the development environment; the Python commands may also work on other platforms)
- Python 3.11 or newer with `venv` and `pip`
- [Ollama](https://ollama.com/) installed and running locally
- The Ollama model `qwen3.5:9b` downloaded

## 2. First-time setup

Clone the repository and run the following commands **from the repository root** (the directory containing `requirements.txt`):

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd <YOUR-REPOSITORY-FOLDER>

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start Ollama using its desktop application or, if needed, in a separate terminal:

```bash
ollama serve
```

Download the model (once) and confirm it is installed:

```bash
ollama pull qwen3.5:9b
ollama list
```

Keep Ollama running whenever you perform a **live** classification or agent simulation. The code defaults to the local endpoint `http://localhost:11434`.

**If you open a new terminal**, return to the project directory and reactivate the virtual environment with `source .venv/bin/activate`.

## 3. Run the syllabus PDF viewer (web interface)

From the project root:

```bash
python -m uvicorn app:app --reload
```

Open **http://127.0.0.1:8000** in a browser. The app supports PDF syllabus uploads, extraction/annotation, and persona-based reactions. Other prototype views are exposed at `/experiments`, `/experiments/authentic`, `/experiments/refined`, and `/showcase`.

For a basic frontend/backend wiring test without live agent responses, use:

```bash
MOCK_AGENTS=1 python -m uvicorn app:app --reload
```

Stop the server with **Ctrl+C**. This web viewer is separate from the command-line AI-policy labeling and three-course experiment below.

## 4. Run the Help-Seeking Rules Engine

The help-seeking coding tool reads the rules in **`rules/rules.json`**. To code its bundled pilot syllabus conditions:

```bash
python -m rules.rule_engine \
  --all-authentic \
  --output-dir rules/results_v3
```

To code a **single text excerpt** (UTF-8 `.txt`):

```bash
python -m rules.rule_engine \
  --text-file path/to/syllabus_excerpt.txt \
  --output-dir rules/results_custom
```

To compare the bundled conditions against the repository's **provisional** researcher reference draft (not ground truth):

```bash
python -m rules.rule_engine \
  --all-authentic \
  --compare-reference \
  --output-dir rules/results_v3
```

Each coded policy is saved as an `<id>_coded.json` file in the specified output directory. A successful schema/evidence check does **not** establish that the label is correct.

## 5. Run the AI-Policy Rules Engine

This is a **separate** coding tool. It uses **`ai_policy_rules.csv`** and does not replace the help-seeking rules or change the student-agent experiments.

1. Place one UTF-8 syllabus policy excerpt per file in `ai_policy_inputs/`, e.g. `S01.txt`, `S02.txt`, `S03.txt`, and `S04.txt`.
2. Run:

```bash
python ai_policy_label.py \
  --input-dir ai_policy_inputs \
  --output-dir ai_policy_results
```

To test **one** file:

```bash
python ai_policy_label.py \
  --text-file ai_policy_inputs/S01.txt \
  --output-dir ai_policy_results/pilot
```

To inspect the coding prompt without sending a request to Ollama:

```bash
python ai_policy_label.py \
  --input-dir ai_policy_inputs \
  --print-prompt
```

### AI-policy output files

The selected output directory contains:

| File | Description |
| --- | --- |
| `ai_policy_llm_wide.csv` | One row per syllabus, with classifications across the eight AI-policy rules |
| `ai_policy_llm_long.csv` | One row per syllabus/rule, with labels and evidence quotes |
| `ai_policy_llm_binary.csv` | One Yes/No row for each permitted label, useful for IRR analysis |
| `S01_ai_policy_coded.json`, etc. | Full classifications, source text, evidence, validation errors, and repair details |

The script checks label/schema validity and whether evidence quotations occur verbatim in the source. **It cannot establish semantic correctness**; review the labels against the syllabus before using them as research findings.

Line breaks inserted *inside* original sentences can cause exact-quotation validation failures, even if the model identifies the correct passage. Preserve the original wording and use consistent text formatting across evaluation runs.

## 6. Run the three-course memory experiment (Abi, Tim, Alex, Charlie)

The experiment simulates a sequence of **Course A → Course B → Course C**, including instructor clarifications for A and B, agent-authored reflections, and comparisons of Course C under different prior-memory conditions.

First check the configuration without performing a live experiment:

```bash
python -m memory_system.three_course --check-only
```

Run a **small live pilot** with one persona and one trial:

```bash
python -m memory_system.three_course \
  --agents Abi \
  --trials 1 \
  --seed 57 \
  --output-dir results_abc_pilot
```

Run the **four-persona experiment** with three trial seeds:

```bash
python -m memory_system.three_course \
  --trials 3 \
  --seed 57 \
  --output-dir results_v7_four_personas
```

The default agents are **Abi, Tim, Alex, Charlie**. To select multiple specific agents, for example:

```bash
python -m memory_system.three_course \
  --agents Abi Tim \
  --trials 1 \
  --output-dir results_abi_tim
```

For an **offline wiring test** with synthetic placeholder outputs (not valid experimental results):

```bash
python -m memory_system.three_course \
  --mock \
  --trials 1 \
  --output-dir results_abc_mock
```

### Memory experiment outputs

Under the output directory, the experiment writes run-specific folders containing `three_course.json` and agent memory files, plus top-level `three_course_review_<token>.csv` and `three_course_summary_<token>.json` files.

The Course C comparison includes **no previous memory**, **Course A-only memory**, and **Course A+B memory** conditions. Memory retrieval does not prove that an agent used a memory, and an unchanged response is not automatically a failure.

## 7. Tests

The repository includes unit tests for the rules validator and the agent-memory pipeline:

```bash
python -m unittest rules.test_validator -v
python -m unittest \
  memory_system.test_charlie_v7 \
  memory_system.test_alex_v7 \
  memory_system.test_three_course \
  memory_system.test_retrieval_application -v
```

Some tests are offline, while live experiment runs require Ollama. If a test fails, inspect its traceback rather than assuming the model-generated outputs are correct.

## 8. Project layout

```text
.
├── app.py                       # FastAPI web application
├── agent_backend.py             # Agent adapter for the web viewer
├── pdf_pipeline.py              # PDF parsing and syllabus annotation
├── ai_policy_label.py           # Classroom AI-policy coding CLI
├── ai_policy_rules.csv          # AI-policy rule definitions
├── ai_policy_inputs/            # Put AI-policy .txt excerpts here
├── rules/
│   ├── rule_engine.py           # Help-seeking coding CLI
│   ├── rules.json               # Help-seeking rule definitions
│   └── validator.py
├── memory_system/
│   ├── three_course.py          # A → B → C simulation CLI
│   └── ...                      # Agent memory, retrieval, and tests
├── personas/                    # Abi, Tim, Alex, Charlie bootstrap profiles
├── persona/                     # Generative agent implementation
├── templates/                   # Web pages
├── static/                      # Web assets
└── requirements.txt
```

## 9. Configuration and troubleshooting

- **Ollama connection fails:** Confirm Ollama is running and `ollama list` contains `qwen3.5:9b`. Most tools accept `--ollama-url`; the command-line tools also default to `OLLAMA_BASE_URL` or `http://localhost:11434`.
- **Import/module not found:** Activate `.venv`, install `requirements.txt`, and run commands from the repository root.
- **LLM takes a long time or runs out of memory:** Start with a single agent or one syllabus. The memory experiment defaults to a **32,768-token** context; on limited hardware, a smaller context may be configured through `OLLAMA_NUM_CTX` (but this changes the experimental setup).
- **Evidence quotation fails validation:** Check original spelling, punctuation, and line breaks, and review the specific validation errors. Do not treat a repaired quotation as proof of correct classification.
- **Reproducibility:** Record the model tag, Ollama version, rule files, exact syllabus text, seed, prompt settings, and any output validation/repair attempts. Do not silently modify datasets between human and LLM coding.

### Optional environment settings for the agent backend

```bash
export OLLAMA_GEN_MODEL=qwen3.5:9b
export OLLAMA_TEMPERATURE=0.2
export OLLAMA_NUM_CTX=32768
export OLLAMA_NUM_PREDICT=2000
```

These correspond to the defaults in `persona/prompt_template/gpt_structure.py` for the memory experiment. The AI-policy CLI has its **own** context and output-token defaults (`--num-ctx 8192`, `--num-predict 1500`).

## 10. GitHub and research-data precautions

Before publishing, inspect the repository for private information, locally generated output, original course documents, and any student data that you do not have permission to redistribute. In particular, avoid committing `.venv/`, local caches, or sensitive research artifacts. Consider a `.gitignore` for those files and experimental outputs.

The repository is a **research prototype**, not a validated predictor of real student decisions or outcomes. Human review and appropriate research validation remain necessary.
