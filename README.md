# Scientific Conflict Detection (Engineering with Generative AI — WS 2026/27)

This repository implements and evaluates LLM-based prompting strategies for detecting and categorizing scientific conflicts between pairs of research papers. Given the text of two papers (`Paper A` and `Paper B`) addressing a shared research question, the pipeline prompts a chat-completion model to identify the core conflicting claim, classify the conflict type, and generate a brief explanation, then compares or inspects those predictions alongside curated gold-standard labels.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt          # Pinned Python dependencies (OpenAI SDK, Pydantic, HTTPX)
├── papers/                   # Open-access PDFs for all three paper pairs
│   ├── Pair1_Paper1.pdf
│   ├── Pair1_Paper2.pdf
│   ├── Pair2_Paper1.pdf
│   ├── Pair2_Paper2.pdf
│   ├── Pair3_Paper1.pdf
│   └── Pair3_Paper2.pdf
├── inputs/                   # Extracted paper titles & text used as model inputs
│   ├── pair1.json
│   ├── pair2.json
│   └── pair3.json
├── gold_labels/            # Reference gold-label annotations with paper metadata & evidence
│   ├── lukose-pair1.json
│   ├── lukose-pair2.json
│   └── lukose-pair3.json
├── outputs/                  # Generated JSON predictions (<pair_id>_<strategy>.json)
│   ├── lukose-pair1_strategy1_zeroshot.json
│   ├── lukose-pair1_strategy2_structured.json
│   ├── lukose-pair2_strategy1_zeroshot.json
│   ├── lukose-pair2_strategy2_structured.json
│   ├── lukose-pair3_strategy1_zeroshot.json
│   └── lukose-pair3_strategy2_structured.json
└── src/
    └── run_prompting.py      # Main script executing both prompting strategies across all pairs
```

---

## Dataset & Paper Pairs

Each file in `inputs/` contains a `pair_id`, titles, and extracted text for two papers (`paper_a_title`, `paper_a_text`, `paper_b_title`, `paper_b_text`), paired with a corresponding reference annotation in `gold_labels/`:

| Pair ID        | Paper A                                                                                         | Paper B                                                                                                        | Gold Conflict Type            |
| :------------- | :---------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------- | :---------------------------- |
| `lukose-pair1` | _Lost in the Middle: How Language Models Use Long Contexts_                                     | _Lost in the Evidence? Reproducing Document Position and Context Size Effects in RAG_                          | `replication_failure`         |
| `lukose-pair2` | _Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting_ | _Are Transformers Effective for Time Series Forecasting?_                                                      | `contradictory_results`       |
| `lukose-pair3` | _Chain-of-Thought Prompting Elicits Reasoning in Large Language Models_                         | _Mind Your Step (by Step): Chain-of-Thought can Reduce Performance on Tasks where Thinking Makes Humans Worse_ | `definition / scope mismatch` |

---

## How the Code Works (`src/run_prompting.py`)

`src/run_prompting.py` uses the official `openai` Python client configured via environment variables, making it compatible with local **Ollama**, **OpenAI**, **OpenRouter**, **Gemini (OpenAI-compatible)**, or any OpenAI-compatible chat completions endpoint:

1. **Loads inputs:** Reads all `*.json` files in `inputs/` in sorted order.
2. **Formats paper pairs:** `build_paper_block()` combines Paper A and Paper B titles and texts into a single prompt context block.
3. **Runs two prompting strategies:**
   - **`strategy1_zeroshot`** (`strategy_1_zero_shot`): Direct zero-shot prompt instructing the model to identify the main scientific conflict and output valid JSON.
   - **`strategy2_structured`** (`strategy_2_structured_comparison`): Structured comparison prompt asking the model to explicitly analyze Paper A's setup/claim, Paper B's setup/claim, and the source of disagreement before producing the final JSON.
4. **Enforces JSON output & taxonomy:** Calls `client.chat.completions.create()` with `temperature=0.0` and `response_format={"type": "json_object"}`. Both strategies constrain `"conflict_type"` to one of:
   - `"Contradictory results"`
   - `"Methodological disagreement"`
   - `"Replication failure"`
   - `"Definition / scope mismatch"`
   - `"Effect-size disagreement"`
   - `"Outdated information"`
5. **Writes predictions:** Saves each output to `outputs/<pair_id>_<strategy>.json`.

### Output Format

Each generated file in `outputs/` follows this schema:

```json
{
  "pair_id": "lukose-pair1",
  "strategy": "strategy1_zeroshot",
  "model": "llama3",
  "prediction": {
    "conflicting_claim": "...",
    "conflict_type": "Replication failure",
    "explanation": "..."
  }
}
```

---

## Step-by-Step Setup & Running Instructions

### Prerequisites

- **Python 3** with `pip` and `venv`
- An LLM backend supporting the OpenAI Chat Completions API and JSON mode (`response_format={"type": "json_object"}`):
  - **Local (default):** [Ollama](https://ollama.com/) running locally
  - **Cloud / Remote:** An API key for OpenAI, OpenRouter, Gemini (OpenAI-compatible endpoint), etc.

### Step 1: Navigate to the Repository Root

Make sure your terminal working directory is the root of this repository (where `requirements.txt`, `inputs/`, and `src/` live):

```bash
cd path/to/genai-conflict-assignment
```

### Step 2: Create and Activate a Virtual Environment

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

Install the pinned packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Step 4: Configure Your LLM Backend

`src/run_prompting.py` reads three environment variables (all optional if using default local Ollama with `llama3`):

| Variable          | Default                     | Description                                            |
| :---------------- | :-------------------------- | :----------------------------------------------------- |
| `OPENAI_BASE_URL` | `http://localhost:11434/v1` | Base URL for the OpenAI-compatible API                 |
| `OPENAI_API_KEY`  | `ollama`                    | API key for the target provider                        |
| `LLM_MODEL`       | `llama3`                    | Model identifier passed to `chat.completions.create()` |

#### Option A: Run Locally with Ollama (Which I have used)

1. Install Ollama from [ollama.com](https://ollama.com/) and start the Ollama service (if not already running):
   ```bash
   ollama serve
   ```
2. In another terminal, pull the default model (`llama3`) or any model you want to test:
   ```bash
   ollama pull llama3
   ```
3. _(Optional)_ If using a different Ollama model, set `LLM_MODEL`:
   ```bash
   export LLM_MODEL="mistral"
   ```

#### Option B: Run with a Remote OpenAI-Compatible API

Export `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `LLM_MODEL` before running the script. For example, with OpenAI:

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="your-api-key-here"
export LLM_MODEL="gpt-4o-mini"
```

_(For OpenRouter or Gemini's OpenAI-compatible endpoint, replace `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `LLM_MODEL` with that provider's values.)_

### Step 5: Run the Prompting Script

Run `src/run_prompting.py` **from the repository root** (it uses relative paths to `inputs/` and `outputs/`):

```bash
python src/run_prompting.py
```

You should see progress printed for all 6 runs (3 paper pairs × 2 prompting strategies):

```text
Running lukose-pair1 | strategy1_zeroshot...
  Saved -> outputs/lukose-pair1_strategy1_zeroshot.json
Running lukose-pair1 | strategy2_structured...
  Saved -> outputs/lukose-pair1_strategy2_structured.json
...
```

> [!NOTE]
> Running the script overwrites existing `<pair_id>_<strategy>.json` files in `outputs/`.

### Step 6: Inspect & Compare Results

- View generated predictions in `outputs/` (e.g., `outputs/lukose-pair1_strategy1_zeroshot.json` and `outputs/lukose-pair1_strategy2_structured.json`).
- Compare `prediction.conflicting_claim`, `prediction.conflict_type`, and `prediction.explanation` against the ground-truth annotations and supporting evidence in `gold_labels/lukose-pair1.json`, `gold_labels/lukose-pair2.json`, and `gold_labels/lukose-pair3.json`.

---

## Troubleshooting

- **`FileNotFoundError: No input JSON files found in inputs/`**: You ran the script from inside `src/` or another directory. Run `python src/run_prompting.py` from the repository root.
- **Connection error to `localhost:11434`**: Ensure Ollama is running (`ollama serve`) or set `OPENAI_BASE_URL` and `OPENAI_API_KEY` for your remote provider.
- **Model not found**: If using Ollama, verify the model is pulled locally (`ollama list` / `ollama pull llama3`) or update `LLM_MODEL`.
- **`json.JSONDecodeError` when parsing model output**: The selected model returned non-JSON text or ignored `response_format={"type": "json_object"}`. Try a model that supports structured JSON mode.
