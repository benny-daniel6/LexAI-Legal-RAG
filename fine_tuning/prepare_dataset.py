"""
Downloads CUAD (Contract Understanding Atticus Dataset) from HuggingFace,
correctly pairs each row's actual question/clause with its ground-truth answer span,
and splits BY CONTRACT (title) so train and held-out test have ZERO contract leakage.

Outputs:
  - data/cuad_train.jsonl     (Gemma instruction-tuning JSONL with {"text": ...})
  - data/cuad_test_200.jsonl  (held-out evaluation split with {"id", "title", "clause_type", "instruction", "context", "reference"})

Usage:
    python fine_tuning/prepare_dataset.py --train-out data/cuad_train.jsonl --test-out data/cuad_test_200.jsonl --test-size 200
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

GEMMA_TEMPLATE = """\
<start_of_turn>user
You are a specialist legal AI. {instruction}

CONTRACT EXCERPT:
{context}
<end_of_turn>
<start_of_turn>model
{answer}
<end_of_turn>"""

NO_ANSWER_TEXT = "This clause is not explicitly addressed in the provided excerpt."


def _extract_clause_type(question: str) -> str:
    """Extract the CUAD category name from questions like: Highlight the parts related to \"Parties\"..."""
    m = re.search(r'"([^"]+)"', question or "")
    return m.group(1) if m else "General"


def format_example(instruction: str, context: str, answer: str) -> dict:
    return {
        "text": GEMMA_TEMPLATE.format(
            instruction=instruction.strip(),
            context=context.strip()[:2000],
            answer=answer.strip(),
        )
    }


def load_cuad(split: str = "train"):
    """Download CUAD directly as SQuAD-style JSON (works with datasets v4+, which dropped .py scripts)."""
    import io
    import urllib.request
    import zipfile

    urls = [
        "https://github.com/TheAtticusProject/cuad/raw/main/data.zip",
        "https://zenodo.org/record/4595826/files/CUAD_v1.zip",
    ]
    raw_bytes = None
    for url in urls:
        try:
            print(f"Downloading CUAD archive from {url} ...")
            with urllib.request.urlopen(url, timeout=60) as resp:
                raw_bytes = resp.read()
            break
        except Exception as e:
            print(f"Download failed from {url}: {e}")
    if raw_bytes is None:
        return None

    target_names = (
        ("train_separate_questions.json", "CUAD_v1.json", "cuadv1.json")
        if split == "train"
        else ("test.json",)
    )
    rows: list[dict] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        chosen = None
        for name in zf.namelist():
            base = Path(name).name.lower()
            if any(base == t.lower() for t in target_names):
                chosen = name
                break
        if not chosen:
            print(f"Could not find CUAD JSON inside archive. Entries: {zf.namelist()[:15]}")
            return None
        print(f"Parsing {chosen} ...")
        payload = json.loads(zf.read(chosen).decode("utf-8"))

    for article in payload.get("data", []):
        title = article.get("title", "unknown")
        for para in article.get("paragraphs", []):
            context = para.get("context", "")
            for qa in para.get("qas", []):
                ans_list = qa.get("answers", []) or []
                rows.append({
                    "id": qa.get("id", ""),
                    "title": title,
                    "context": context,
                    "question": qa.get("question", ""),
                    "answers": {
                        "text": [a.get("text", "") for a in ans_list if a.get("text")],
                        "answer_start": [a.get("answer_start", 0) for a in ans_list if a.get("text")],
                    },
                })
    print(f"Loaded {len(rows)} QA rows from {chosen}")
    return rows


def build_dataset(
    train_out: str,
    test_out: str,
    max_train: int = 4000,
    test_size: int = 200,
    test_contract_ratio: float = 0.2,
    seed: int = 42,
):
    rng = random.Random(seed)
    train_path = Path(train_out)
    test_path = Path(test_out)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading CUAD dataset...")
    ds = load_cuad("train")
    if ds is None:
        raise RuntimeError("Failed to load CUAD from HuggingFace. Check network access / datasets version.")

    by_contract: dict[str, list[dict]] = defaultdict(list)
    for row in ds:
        context = (row.get("context") or "").strip()
        question = (row.get("question") or "").strip()
        title = (row.get("title") or row.get("id", "unknown")).strip()
        answers = (row.get("answers") or {}).get("text", [])
        if not context or not question:
            continue
        clause_type = _extract_clause_type(question)
        answer = answers[0].strip() if answers else NO_ANSWER_TEXT
        by_contract[title].append({
            "id": str(row.get("id", f"{title}_{len(by_contract[title])}")),
            "title": title,
            "clause_type": clause_type,
            "instruction": question,
            "context": context[:2000],
            "reference": answer,
            "has_answer": bool(answers),
        })

    contracts = sorted(by_contract.keys())
    rng.shuffle(contracts)
    n_test_contracts = max(1, int(len(contracts) * test_contract_ratio))
    test_contracts = set(contracts[:n_test_contracts])
    train_contracts = set(contracts[n_test_contracts:])

    train_rows = [r for t in train_contracts for r in by_contract[t]]
    test_pool = [r for t in test_contracts for r in by_contract[t]]

    # Balance answerable vs unanswerable in train (avoid model collapsing to "not addressed")
    train_pos = [r for r in train_rows if r["has_answer"]]
    train_neg = [r for r in train_rows if not r["has_answer"]]
    rng.shuffle(train_pos)
    rng.shuffle(train_neg)
    target_neg = min(len(train_neg), max(1, len(train_pos) // 3))
    train_selected = train_pos[: max_train - target_neg] + train_neg[:target_neg]
    rng.shuffle(train_selected)

    # Stratified sample of answerable held-out clauses across clause types for EM/F1/ROUGE-L eval
    test_pos_by_type: dict[str, list[dict]] = defaultdict(list)
    for r in test_pool:
        if r["has_answer"]:
            test_pos_by_type[r["clause_type"]].append(r)
    for items in test_pos_by_type.values():
        rng.shuffle(items)

    test_selected: list[dict] = []
    types = sorted(test_pos_by_type.keys())
    idx = 0
    while len(test_selected) < test_size and types:
        ctype = types[idx % len(types)]
        if test_pos_by_type[ctype]:
            test_selected.append(test_pos_by_type[ctype].pop())
            idx += 1
        else:
            types.remove(ctype)

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_selected:
            f.write(json.dumps(format_example(r["instruction"], r["context"], r["reference"])) + "\n")

    with open(test_path, "w", encoding="utf-8") as f:
        for r in test_selected:
            f.write(json.dumps(r) + "\n")

    print(
        f"Saved {len(train_selected)} train examples ({len(train_contracts)} contracts) -> {train_path}\n"
        f"Saved {len(test_selected)} held-out test clauses ({len(test_contracts)} disjoint contracts) -> {test_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-out", "--output", dest="train_out", default="data/cuad_train.jsonl")
    parser.add_argument("--test-out", default="data/cuad_test_200.jsonl")
    parser.add_argument("--max-train", type=int, default=4000)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(args.train_out, args.test_out, args.max_train, args.test_size, seed=args.seed)
