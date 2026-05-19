"""Validate synthetic tool trajectory data.

Usage:
    python scripts/validate_synthetic_data.py --input data/synthetic/synthetic_train.jsonl
    python scripts/validate_synthetic_data.py --input data/synthetic/ --recursive
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

VALID_ROLES = {"system", "user", "assistant", "tool"}
REQUIRED_FIELDS = {"id", "source", "messages", "tools", "metadata"}


def validate_sample(sample: dict) -> list[str]:
    """Validate a single sample. Returns list of error descriptions."""
    errors = []

    # Check top-level fields
    for field in REQUIRED_FIELDS:
        if field not in sample:
            errors.append(f"Missing field: {field}")
    if "messages" not in sample:
        return errors

    messages = sample["messages"]
    tools = sample.get("tools", [])
    tool_names = {t["name"] for t in tools}
    required_by_tool = {}
    for t in tools:
        params = t.get("parameters", {})
        required_by_tool[t["name"]] = set(params.get("required", []))

    # Check messages
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role not in VALID_ROLES:
            errors.append(f"msg[{i}]: invalid role '{role}'")

        if role == "tool":
            if "name" not in msg:
                errors.append(f"msg[{i}]: tool message missing 'name'")
            elif msg["name"] not in tool_names:
                errors.append(f"msg[{i}]: tool '{msg['name']}' not in tools")
            if "content" not in msg:
                errors.append(f"msg[{i}]: tool message missing 'content'")

        if role == "assistant" and "tool_calls" in msg:
            for j, tc in enumerate(msg["tool_calls"]):
                if "name" not in tc:
                    errors.append(f"msg[{i}].tool_calls[{j}]: missing 'name'")
                elif tc["name"] not in tool_names:
                    errors.append(f"msg[{i}].tool_calls[{j}]: '{tc['name']}' not in tools")
                if "arguments" not in tc:
                    errors.append(f"msg[{i}].tool_calls[{j}]: missing 'arguments'")
                elif not isinstance(tc["arguments"], dict):
                    errors.append(f"msg[{i}].tool_calls[{j}]: arguments not a dict")
                else:
                    # Check required args
                    if tc.get("name") in required_by_tool:
                        for req in required_by_tool[tc["name"]]:
                            if req not in tc["arguments"]:
                                errors.append(f"msg[{i}].tool_calls[{j}]: missing required arg '{req}'")

        # Check JSON validity of tool content
        if role == "tool" and "content" in msg:
            try:
                json.loads(msg["content"])
            except (json.JSONDecodeError, TypeError):
                errors.append(f"msg[{i}]: tool content is not valid JSON")

    # Check tool schemas
    for t in tools:
        if "name" not in t:
            errors.append("tool: missing 'name'")
        if "parameters" not in t:
            errors.append(f"tool '{t.get('name', '?')}': missing 'parameters'")

    # Check metadata
    meta = sample.get("metadata", {})
    if "task_type" not in meta:
        errors.append("metadata: missing 'task_type'")
    if "split" not in meta:
        errors.append("metadata: missing 'split'")

    return errors


def validate_file(path: str) -> dict:
    """Validate all samples in a JSONL file."""
    stats = {
        "file": path,
        "total": 0,
        "valid": 0,
        "invalid": 0,
        "errors": [],
        "task_types": Counter(),
        "env_types": Counter(),
        "split": Counter(),
    }

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            stats["total"] += 1
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as e:
                stats["invalid"] += 1
                stats["errors"].append(f"Line {line_num}: JSON parse error: {e}")
                continue

            errs = validate_sample(sample)
            if errs:
                stats["invalid"] += 1
                for e in errs:
                    stats["errors"].append(f"Line {line_num} (id={sample.get('id', '?')}): {e}")
            else:
                stats["valid"] += 1

            meta = sample.get("metadata", {})
            stats["task_types"][meta.get("task_type", "unknown")] += 1
            stats["env_types"][meta.get("env_type", "unknown")] += 1
            stats["split"][meta.get("split", "unknown")] += 1

    return stats


def print_stats(stats: dict):
    """Print validation statistics."""
    print(f"\n{'='*60}")
    print(f"File: {stats['file']}")
    print(f"{'='*60}")
    print(f"Total samples: {stats['total']}")
    print(f"Valid:          {stats['valid']}")
    print(f"Invalid:        {stats['invalid']}")

    if stats["task_types"]:
        print(f"\nTask type distribution:")
        for k, v in stats["task_types"].most_common():
            print(f"  {k}: {v}")

    if stats["env_types"]:
        print(f"\nEnv type distribution:")
        for k, v in stats["env_types"].most_common():
            print(f"  {k}: {v}")

    if stats["errors"]:
        print(f"\nFirst 20 errors:")
        for e in stats["errors"][:20]:
            print(f"  - {e}")
        if len(stats["errors"]) > 20:
            print(f"  ... and {len(stats['errors']) - 20} more")


def main():
    parser = argparse.ArgumentParser(description="Validate synthetic tool trajectory data")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file or directory")
    parser.add_argument("--recursive", action="store_true", help="Recursively find .jsonl files")
    args = parser.parse_args()

    input_path = Path(args.input)
    files = []

    if input_path.is_file():
        files = [str(input_path)]
    elif input_path.is_dir():
        if args.recursive:
            files = sorted(str(p) for p in input_path.rglob("*.jsonl"))
        else:
            files = sorted(str(p) for p in input_path.glob("*.jsonl"))
    else:
        print(f"Error: {input_path} not found")
        sys.exit(1)

    if not files:
        print(f"No .jsonl files found in {input_path}")
        sys.exit(1)

    total_valid = 0
    total_invalid = 0

    for f in files:
        stats = validate_file(f)
        print_stats(stats)
        total_valid += stats["valid"]
        total_invalid += stats["invalid"]

    print(f"\n{'='*60}")
    print(f"SUMMARY: {len(files)} files, {total_valid} valid, {total_invalid} invalid")
    print(f"{'='*60}")

    sys.exit(0 if total_invalid == 0 else 1)


if __name__ == "__main__":
    main()
