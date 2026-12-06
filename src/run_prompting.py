import json
import os
from pathlib import Path
from openai import OpenAI

# Works with OpenAI, OpenRouter, Gemini OpenAI-compat, or local Ollama:
# Example for Ollama: OPENAI_BASE_URL="http://localhost:11434/v1" OPENAI_API_KEY="ollama"
client = OpenAI(
    base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
)
MODEL_NAME = os.getenv("LLM_MODEL", "llama3")

ALLOWED_CONFLICT_TYPES = [
    "Contradictory results",
    "Methodological disagreement",
    "Replication failure",
    "Definition / scope mismatch",
    "Effect-size disagreement",
    "Outdated information",
]


def build_paper_block(pair_data: dict) -> str:
    return (
        f"=== PAPER A ===\n"
        f"Title: {pair_data['paper_a_title']}\n"
        f"Text:\n{pair_data['paper_a_text']}\n\n"
        f"=== PAPER B ===\n"
        f"Title: {pair_data['paper_b_title']}\n"
        f"Text:\n{pair_data['paper_b_text']}"
    )


def strategy_1_zero_shot(paper_block: str) -> str:
    """Strategy 1: Direct zero-shot instruction."""
    return f"""You are analyzing two scientific papers that address the same research question.
Identify the main scientific conflict between Paper A and Paper B.

Return ONLY valid JSON with these exact keys:
- "conflicting_claim": string stating the main claim on which the papers disagree
- "conflict_type": string, MUST be one of {json.dumps(ALLOWED_CONFLICT_TYPES)}
- "explanation": string of 2 to 4 sentences explaining the disagreement

{paper_block}
"""


def strategy_2_structured_comparison(paper_block: str) -> str:
    """Strategy 2: Structured step-by-step comparison of claims, setup, and scope."""
    return f"""You are a scientific literature analyst comparing two papers on the same research question.

Before producing your final JSON, carefully compare:
1. Paper A's core claim and experimental/methodological setup.
2. Paper B's core claim and experimental/methodological setup.
3. Whether the disagreement comes from direct opposite findings, a failed replication, different methods/baselines, differing definitions/task scopes, effect magnitude, or newer evidence.

Then return ONLY valid JSON with these exact keys:
- "conflicting_claim": string stating the specific substantive claim on which Paper A and Paper B disagree
- "conflict_type": string, MUST be exact match from {json.dumps(ALLOWED_CONFLICT_TYPES)}
- "explanation": string of 2 to 4 sentences explaining the disagreement and citing the specific methodological, experimental, or scope differences

{paper_block}
"""


STRATEGIES = {
    "strategy1_zeroshot": strategy_1_zero_shot,
    "strategy2_structured": strategy_2_structured_comparison,
}


def query_llm(prompt: str) -> dict:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "You output strictly valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    raw = response.choices[0].message.content.strip()
    return json.loads(raw)


def main():
    inputs_dir = Path("inputs")
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    input_files = sorted(inputs_dir.glob("*.json"))
    if not input_files:
        raise FileNotFoundError("No input JSON files found in inputs/")

    for input_path in input_files:
        pair_data = json.loads(input_path.read_text(encoding="utf-8"))
        pair_id = pair_data["pair_id"]
        paper_block = build_paper_block(pair_data)

        for strat_name, prompt_fn in STRATEGIES.items():
            print(f"Running {pair_id} | {strat_name}...")
            prompt = prompt_fn(paper_block)
            result = query_llm(prompt)

            output_record = {
                "pair_id": pair_id,
                "strategy": strat_name,
                "model": MODEL_NAME,
                "prediction": result,
            }
            out_file = outputs_dir / f"{pair_id}_{strat_name}.json"
            out_file.write_text(json.dumps(output_record, indent=2), encoding="utf-8")
            print(f"  Saved -> {out_file}")


if __name__ == "__main__":
    main()