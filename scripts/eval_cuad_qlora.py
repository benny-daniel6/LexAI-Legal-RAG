"""
Automated CUAD evaluation: compares base google/gemma-2-2b-it vs. QLoRA fine-tuned adapter
on a held-out CUAD test split (150-200 contract clauses, zero contract overlap).

Metrics:
  - SQuAD Token F1 (0-100) + paired bootstrap 95% CI on delta
  - Exact Match (EM, 0-100)
  - ROUGE-L F1 (0-100, pure Python LCS — no extra dependency required)
  - Per-clause-type F1 breakdown

Usage (on Colab / Kaggle T4 GPU):
    python scripts/eval_cuad_qlora.py \
        --test-file data/cuad_test_200.jsonl \
        --adapter-dir adapters/legal_gemma2 \
        --out scripts/results/cuad_qlora_eval.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path

PROMPT_PREFIX = """\
<start_of_turn>user
You are a specialist legal AI. {instruction}

CONTRACT EXCERPT:
{context}
<end_of_turn>
<start_of_turn>model
"""


def normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(prediction: str, reference: str) -> float:
    p_toks = normalize_answer(prediction).split()
    r_toks = normalize_answer(reference).split()
    if not p_toks and not r_toks:
        return 1.0
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0


def rouge_l_f1(prediction: str, reference: str) -> float:
    p = normalize_answer(prediction).split()
    r = normalize_answer(reference).split()
    if not p or not r:
        return 0.0
    # Standard DP LCS (space-optimized)
    prev = [0] * (len(r) + 1)
    for tok_p in p:
        curr = [0] * (len(r) + 1)
        for j, tok_r in enumerate(r, 1):
            curr[j] = prev[j - 1] + 1 if tok_p == tok_r else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(p)
    rec = lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def paired_bootstrap_ci(base_scores: list[float], ft_scores: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(base_scores)
    diffs = [ft - b for b, ft in zip(base_scores, ft_scores)]
    samples = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        samples.append(sum(diffs[i] for i in idx) / n * 100.0)
    samples.sort()
    return [round(samples[int(0.025 * n_boot)], 2), round(samples[int(0.975 * n_boot)], 2)]


def score_predictions(rows: list[dict], preds: list[str]) -> tuple[dict, list[float]]:
    f1s, ems, rls = [], [], []
    by_type = defaultdict(list)
    for row, pred in zip(rows, preds):
        ref = row["reference"]
        f1 = token_f1(pred, ref)
        em = exact_match(pred, ref)
        rl = rouge_l_f1(pred, ref)
        f1s.append(f1)
        ems.append(em)
        rls.append(rl)
        by_type[row.get("clause_type", "General")].append(f1)
    n = max(1, len(rows))
    summary = {
        "n": len(rows),
        "token_f1": round(sum(f1s) / n * 100.0, 2),
        "exact_match": round(sum(ems) / n * 100.0, 2),
        "rouge_l": round(sum(rls) / n * 100.0, 2),
        "per_clause_f1": {k: round(sum(v) / len(v) * 100.0, 2) for k, v in sorted(by_type.items())},
    }
    return summary, f1s


def generate_batch(model, tokenizer, rows: list[dict], max_new_tokens: int = 160) -> list[str]:
    import torch

    preds = []
    model.eval()
    for i, row in enumerate(rows, 1):
        prompt = PROMPT_PREFIX.format(instruction=row["instruction"], context=row["context"][:2000])
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1800).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(gen, skip_special_tokens=True).split("<end_of_turn>")[0].strip()
        preds.append(text)
        if i % 25 == 0 or i == len(rows):
            print(f"  Generated {i}/{len(rows)}", flush=True)
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="google/gemma-2-2b-it")
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--test-file", default="data/cuad_test_200.jsonl")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN", ""))
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--out", default="scripts/results/cuad_qlora_eval.json")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = [json.loads(line) for line in Path(args.test_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(rows)} held-out CUAD clauses from {args.test_file}")

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=args.hf_token or None)
    tokenizer.pad_token = tokenizer.eos_token

    t0 = time.perf_counter()
    print("[1/2] Evaluating BASE model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb_config, device_map="auto", token=args.hf_token or None
    )
    base_preds = generate_batch(base_model, tokenizer, rows, args.max_new_tokens)
    base_summary, base_f1s = score_predictions(rows, base_preds)

    print("[2/2] Evaluating QLoRA FINE-TUNED model...")
    ft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    ft_preds = generate_batch(ft_model, tokenizer, rows, args.max_new_tokens)
    ft_summary, ft_f1s = score_predictions(rows, ft_preds)

    delta_f1 = round(ft_summary["token_f1"] - base_summary["token_f1"], 2)
    delta_em = round(ft_summary["exact_match"] - base_summary["exact_match"], 2)
    delta_rl = round(ft_summary["rouge_l"] - base_summary["rouge_l"], 2)
    ci_95 = paired_bootstrap_ci(base_f1s, ft_f1s)

    report = {
        "base_model": args.base_model,
        "adapter_dir": args.adapter_dir,
        "test_file": args.test_file,
        "n_clauses": len(rows),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "base": base_summary,
        "qlora": ft_summary,
        "delta": {
            "token_f1": delta_f1,
            "token_f1_ci95": ci_95,
            "exact_match": delta_em,
            "rouge_l": delta_rl,
        },
        "resume_line": (
            f"{delta_f1:+.1f} Token F1 ({base_summary['token_f1']:.1f} -> {ft_summary['token_f1']:.1f}, "
            f"95% CI [{ci_95[0]:+.1f}, {ci_95[1]:+.1f}]), {delta_rl:+.1f} ROUGE-L, {delta_em:+.1f} EM "
            f"over base Gemma 2B on {len(rows)} held-out CUAD clauses."
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + report["resume_line"])


if __name__ == "__main__":
    main()
