"""Generate 5k no-tool negative samples from ultrachat and smoltalk.

Output: data/processed/by_source/negative.jsonl
Format: unified OpenAI-style tool-calling JSONL (no tool_calls, task_type=no_tool)
"""

import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "by_source" / "negative.jsonl"

SYSTEM_PROMPT = "You are a helpful assistant. Answer the user's questions clearly and concisely."


def load_ultrachat(path: str, n: int, seed: int) -> list[dict]:
    """Load n samples from ultrachat parquet files."""
    data_dir = Path(path) / "data"
    all_rows = []
    for f in sorted(data_dir.glob("train_sft-*.parquet")):
        table = pq.read_table(str(f))
        prompts = table.column("prompt").to_pylist()
        messages_list = table.column("messages").to_pylist()
        for p, m in zip(prompts, messages_list):
            all_rows.append((p, m))
        if len(all_rows) >= n * 3:
            break

    rng = random.Random(seed)
    sampled = rng.sample(all_rows, min(n, len(all_rows)))
    results = []
    for i, (prompt, messages_raw) in enumerate(sampled):
        messages = _parse_messages_ultrachat(messages_raw, prompt)
        if messages is None:
            continue
        results.append({
            "id": f"negative_ultra_{i:06d}",
            "source": "negative",
            "messages": messages,
            "tools": [],
            "metadata": {
                "task_type": "no_tool",
                "split": "train",
                "group_id": f"ultra_{i // 10}",
                "env_type": "no_tool",
            },
        })
    return results


def load_smoltalk(path: str, n: int, seed: int) -> list[dict]:
    """Load n samples from smoltalk parquet files (everyday-conversations + smol-magpie-ultra)."""
    data_dir = Path(path) / "data"
    all_rows = []

    # everyday-conversations (2260 rows)
    ec_file = data_dir / "everyday-conversations" / "train-00000-of-00001.parquet"
    if ec_file.exists():
        table = pq.read_table(str(ec_file))
        msgs = table.column("messages").to_pylist()
        all_rows.extend(msgs)

    # smol-magpie-ultra (if need more)
    if len(all_rows) < n:
        for f in sorted((data_dir / "smol-magpie-ultra").glob("train-*.parquet")):
            table = pq.read_table(str(f))
            msgs = table.column("messages").to_pylist()
            all_rows.extend(msgs)
            if len(all_rows) >= n * 2:
                break

    rng = random.Random(seed + 1000)
    sampled = rng.sample(all_rows, min(n, len(all_rows)))
    results = []
    for i, messages_raw in enumerate(sampled):
        messages = _parse_messages_smoltalk(messages_raw)
        if messages is None:
            continue
        results.append({
            "id": f"negative_smol_{i:06d}",
            "source": "negative",
            "messages": messages,
            "tools": [],
            "metadata": {
                "task_type": "no_tool",
                "split": "train",
                "group_id": f"smol_{i // 10}",
                "env_type": "no_tool",
            },
        })
    return results


def _parse_messages_ultrachat(messages_raw, prompt: str) -> list[dict] | None:
    """Parse ultrachat messages into unified format."""
    if isinstance(messages_raw, str):
        try:
            messages_raw = json.loads(messages_raw)
        except json.JSONDecodeError:
            return None

    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if isinstance(messages_raw, list):
        for m in messages_raw:
            if isinstance(m, dict):
                role = m.get("role", "user")
                content = m.get("content", "")
                if role in ("user", "assistant") and content:
                    msgs.append({"role": role, "content": content})
    else:
        msgs.append({"role": "user", "content": str(prompt)})

    # Ensure at least user + assistant
    if len(msgs) < 3:
        return None
    return msgs


def _parse_messages_smoltalk(messages_raw) -> list[dict] | None:
    """Parse smoltalk messages into unified format."""
    if isinstance(messages_raw, str):
        try:
            messages_raw = json.loads(messages_raw)
        except json.JSONDecodeError:
            return None

    if not isinstance(messages_raw, list) or len(messages_raw) < 2:
        return None

    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in messages_raw:
        if isinstance(m, dict):
            role = m.get("role", "user")
            content = m.get("content", "")
            if role in ("user", "assistant") and content:
                msgs.append({"role": role, "content": content})

    # Must have at least one user and one assistant
    roles = [m["role"] for m in msgs[1:]]
    if "user" not in roles or "assistant" not in roles:
        return None
    return msgs


def main():
    parser = argparse.ArgumentParser(description="Generate no-tool negative samples")
    parser.add_argument("--ultrachat-path", default=str(PROJECT_ROOT / "data" / "ultrachat_200k"))
    parser.add_argument("--smoltalk-path", default=str(PROJECT_ROOT / "data" / "smoltalk"))
    parser.add_argument("--num-ultrachat", type=int, default=2500)
    parser.add_argument("--num-smoltalk", type=int, default=2500)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading {args.num_ultrachat} samples from ultrachat...")
    ultra_samples = load_ultrachat(args.ultrachat_path, args.num_ultrachat, args.seed)
    print(f"  Got {len(ultra_samples)} valid samples")

    print(f"Loading {args.num_smoltalk} samples from smoltalk...")
    smol_samples = load_smoltalk(args.smoltalk_path, args.num_smoltalk, args.seed)
    print(f"  Got {len(smol_samples)} valid samples")

    all_samples = ultra_samples + smol_samples
    rng = random.Random(args.seed)
    rng.shuffle(all_samples)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\nTotal: {len(all_samples)} samples -> {output_path}")

    # Stats
    ultra_count = sum(1 for s in all_samples if s["id"].startswith("negative_ultra"))
    smol_count = sum(1 for s in all_samples if s["id"].startswith("negative_smol"))
    print(f"  ultrachat: {ultra_count}")
    print(f"  smoltalk:  {smol_count}")

    # Verify format
    with open(output_path, "r") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            assert "messages" in obj
            assert "tools" in obj
            assert obj["tools"] == []
            assert obj["metadata"]["task_type"] == "no_tool"
            roles = [m["role"] for m in obj["messages"]]
            assert "user" in roles and "assistant" in roles
    print("Format verification passed.")


if __name__ == "__main__":
    main()
