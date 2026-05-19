"""Split all datasets by group_id into train/validation/eval.

Output:
  data/processed/train.jsonl       (~90k)
  data/processed/validation.jsonl  (~5k)
  data/eval/seen_tool_eval.jsonl       (2k)
  data/eval/synthetic_exec_eval.jsonl  (1.5k)
  data/eval/unseen_tool_eval.jsonl     (1k)
  data/eval/negative_eval.jsonl        (500)
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples


def split_by_group(samples: list[dict], train_ratio=0.9, val_ratio=0.05, seed=42) -> tuple[list, list]:
    """Split samples by group_id. Returns (train, val). Eval remainder is implicit."""
    groups = defaultdict(list)
    for s in samples:
        groups[s["metadata"]["group_id"]].append(s)

    rng = random.Random(seed)
    group_ids = sorted(groups.keys())
    rng.shuffle(group_ids)

    n = len(group_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train, val = [], []
    for i, gid in enumerate(group_ids):
        if i < n_train:
            train.extend(groups[gid])
        elif i < n_train + n_val:
            val.extend(groups[gid])
        else:
            train.extend(groups[gid])  # remainder goes to train for public datasets

    return train, val


def main():
    parser = argparse.ArgumentParser(description="Split datasets by group")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "data" / "processed" / "by_source"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--eval-dir", default=str(PROJECT_ROOT / "data" / "eval"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    eval_dir = Path(args.eval_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Load all sources
    sources = ["xlam", "toucan", "hermes", "toolace", "apigen", "negative"]
    all_train, all_val = [], []

    for src in sources:
        fpath = input_dir / f"{src}.jsonl"
        if not fpath.exists():
            print(f"  Skip {src}: file not found")
            continue
        samples = load_jsonl(fpath)
        print(f"  {src}: {len(samples)} samples")

        train, val = split_by_group(samples, seed=args.seed)
        all_train.extend(train)
        all_val.extend(val)
        print(f"    -> train: {len(train)}, val: {len(val)}")

    # Load synthetic (already split)
    synth_train = load_jsonl(PROJECT_ROOT / "data" / "synthetic" / "synthetic_train.jsonl")
    synth_val = load_jsonl(PROJECT_ROOT / "data" / "synthetic" / "synthetic_validation.jsonl")
    synth_eval = load_jsonl(PROJECT_ROOT / "data" / "synthetic" / "synthetic_eval.jsonl")
    print(f"  synthetic: train={len(synth_train)}, val={len(synth_val)}, eval={len(synth_eval)}")

    all_train.extend(synth_train)
    all_val.extend(synth_val)

    # Shuffle
    rng = random.Random(args.seed)
    rng.shuffle(all_train)
    rng.shuffle(all_val)

    # Write train/val
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "validation.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for s in all_train:
            s["metadata"]["split"] = "train"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for s in all_val:
            s["metadata"]["split"] = "validation"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\nTrain: {len(all_train)} -> {train_path}")
    print(f"Val:   {len(all_val)} -> {val_path}")

    # Build eval sets
    # 1. synthetic_exec_eval: from synthetic eval
    with open(eval_dir / "synthetic_exec_eval.jsonl", "w", encoding="utf-8") as f:
        for s in synth_eval:
            s["metadata"]["split"] = "eval"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"synthetic_exec_eval: {len(synth_eval)}")

    # 2. seen_tool_eval: sample from public val (tool schemas seen in train)
    seen_eval = rng.sample(all_val, min(2000, len(all_val)))
    with open(eval_dir / "seen_tool_eval.jsonl", "w", encoding="utf-8") as f:
        for s in seen_eval:
            s["metadata"]["split"] = "eval"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"seen_tool_eval: {len(seen_eval)}")

    # 3. negative_eval: generate separate no-tool eval (hardcoded questions)
    negative_eval = _generate_negative_eval(500, args.seed)
    with open(eval_dir / "negative_eval.jsonl", "w", encoding="utf-8") as f:
        for s in negative_eval:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"negative_eval: {len(negative_eval)}")

    # 4. unseen_tool_eval: placeholder (1k from val with different group_ids)
    # For now, take from val that wasn't sampled for seen_tool
    remaining_val = [s for s in all_val if s not in seen_eval]
    unseen_eval = rng.sample(remaining_val, min(1000, len(remaining_val)))
    with open(eval_dir / "unseen_tool_eval.jsonl", "w", encoding="utf-8") as f:
        for s in unseen_eval:
            s["metadata"]["split"] = "eval"
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"unseen_tool_eval: {len(unseen_eval)}")


def _generate_negative_eval(n: int, seed: int) -> list[dict]:
    """Generate no-tool eval samples with questions that should NOT trigger tool calls."""
    rng = random.Random(seed)
    questions = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
        "Write a haiku about spring.",
        "What are the benefits of exercise?",
        "How does photosynthesis work?",
        "What is the meaning of life?",
        "Explain the theory of relativity.",
        "What is machine learning?",
        "How do airplanes fly?",
        "What causes rainbows?",
        "Tell me a joke.",
        "What is the history of the internet?",
        "How does the human brain work?",
        "What are the planets in our solar system?",
        "Explain climate change.",
        "What is blockchain technology?",
        "How do vaccines work?",
        "What is the Renaissance?",
        "Explain the water cycle.",
        "What are the principles of democracy?",
    ]

    samples = []
    for i in range(n):
        q = questions[i % len(questions)]
        samples.append({
            "id": f"neg_eval_{i:06d}",
            "source": "negative_eval",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant. Answer the user's questions clearly and concisely."},
                {"role": "user", "content": q},
            ],
            "tools": [],
            "metadata": {
                "task_type": "no_tool",
                "split": "eval",
                "group_id": f"neg_eval_{i // 10}",
                "env_type": "no_tool",
            },
        })
    return samples


if __name__ == "__main__":
    main()
