"""Convert all public datasets to unified OpenAI-style tool-calling JSONL format.

Target counts (per Plan.md):
  xLAM: 35k, Toucan: 20k, Hermes: 10k, ToolACE: 10k, APIGen-MT: 5k
"""

import argparse
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── xLAM ──────────────────────────────────────────────────────────────────────

def convert_xlam(data_path: str, max_samples: int, seed: int) -> list[dict]:
    fp = Path(data_path)
    with open(fp / "xlam_function_calling_60k.json") as f:
        raw = json.load(f)

    rng = random.Random(seed)
    if len(raw) > max_samples:
        raw = rng.sample(raw, max_samples)

    samples = []
    for idx, item in enumerate(raw):
        query = item.get("query", "")
        tools_raw = item.get("tools", [])
        answers_raw = item.get("answers", [])

        if isinstance(tools_raw, str):
            tools_raw = json.loads(tools_raw)
        if isinstance(answers_raw, str):
            answers_raw = json.loads(answers_raw)

        tools = []
        for t in tools_raw:
            if isinstance(t, str):
                t = json.loads(t)
            tools.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {}),
                },
            })

        tool_calls = []
        for i, a in enumerate(answers_raw):
            if isinstance(a, str):
                a = json.loads(a)
            tool_calls.append({
                "id": f"call_{i}",
                "type": "function",
                "function": {
                    "name": a.get("name", ""),
                    "arguments": json.dumps(a.get("arguments", {}), ensure_ascii=False),
                },
            })

        messages = [
            {"role": "system", "content": "You are a helpful assistant with access to tools. Use them when appropriate."},
            {"role": "user", "content": query},
            {"role": "assistant", "tool_calls": tool_calls},
        ]

        task_type = "multi_tool" if len(tool_calls) > 1 else "single_tool"
        group_id = f"xlam_{idx // 10}"

        samples.append({
            "id": f"xlam_{idx:06d}",
            "source": "xlam",
            "messages": messages,
            "tools": tools,
            "metadata": {"task_type": task_type, "split": "train", "group_id": group_id, "env_type": "mixed"},
        })
    return samples


# ── Toucan ────────────────────────────────────────────────────────────────────

def convert_toucan(data_path: str, max_samples: int, seed: int) -> list[dict]:
    fp = Path(data_path)
    parquet_files = sorted(fp.glob("*.parquet"))

    rng = random.Random(seed)
    all_rows = []
    for pf in parquet_files:
        table = pq.read_table(str(pf), columns=["uuid", "messages", "available_tools"])
        for i in range(len(table)):
            all_rows.append({
                "uuid": str(table.column("uuid")[i].as_py()),
                "messages": table.column("messages")[i].as_py(),
                "available_tools": table.column("available_tools")[i].as_py(),
            })
        if len(all_rows) >= max_samples * 2:
            break

    if len(all_rows) > max_samples:
        all_rows = rng.sample(all_rows, max_samples)

    samples = []
    for idx, row in enumerate(all_rows):
        msgs_raw = row["messages"]
        if isinstance(msgs_raw, str):
            msgs_raw = json.loads(msgs_raw)

        tools_raw = row["available_tools"]
        if isinstance(tools_raw, str):
            tools_raw = json.loads(tools_raw)

        tools = []
        for t in tools_raw:
            if "function" in t:
                tools.append(t)
            else:
                tools.append({"type": "function", "function": t})

        messages = []
        for m in msgs_raw:
            role = m.get("role", "user")
            msg = {"role": role, "content": m.get("content", "")}
            if "tool_calls" in m and m["tool_calls"]:
                msg["tool_calls"] = []
                for i, tc in enumerate(m["tool_calls"]):
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", {})
                    if isinstance(args, dict):
                        args = json.dumps(args, ensure_ascii=False)
                    msg["tool_calls"].append({
                        "id": tc.get("id", f"call_{i}"),
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args},
                    })
            if "tool_call_id" in m:
                msg["tool_call_id"] = m["tool_call_id"]
            if "name" in m and role == "tool":
                msg["name"] = m["name"]
            messages.append(msg)

        has_tc = any(m.get("tool_calls") for m in messages)
        tc_count = sum(1 for m in messages if m.get("tool_calls"))
        task_type = "multi_tool" if tc_count > 1 else "single_tool" if has_tc else "no_tool"

        samples.append({
            "id": f"toucan_{idx:06d}",
            "source": "toucan",
            "messages": messages,
            "tools": tools,
            "metadata": {"task_type": task_type, "split": "train", "group_id": f"toucan_{idx // 10}", "env_type": "mixed"},
        })
    return samples


# ── Hermes ────────────────────────────────────────────────────────────────────

def convert_hermes(data_path: str, max_samples: int, seed: int) -> list[dict]:
    fp = Path(data_path)
    parquet_files = sorted(fp.glob("*.parquet"))

    rng = random.Random(seed)
    all_rows = []
    for pf in parquet_files:
        table = pq.read_table(str(pf))
        for i in range(len(table)):
            all_rows.append({
                "messages": table.column("messages")[i].as_py(),
            })
        if len(all_rows) >= max_samples * 2:
            break

    if len(all_rows) > max_samples:
        all_rows = rng.sample(all_rows, max_samples)

    samples = []
    for idx, row in enumerate(all_rows):
        msgs_raw = row["messages"]
        if isinstance(msgs_raw, str):
            msgs_raw = json.loads(msgs_raw)

        tools = []
        messages = []
        for m in msgs_raw:
            role = m.get("role", "user")
            content = m.get("content", "")
            msg = {"role": role, "content": content}

            if role == "assistant":
                tc_match = re.findall(r'', content, re.DOTALL)
                if tc_match:
                    tool_calls = []
                    for i, tc_str in enumerate(tc_match):
                        try:
                            tc = json.loads(tc_str.strip())
                            args = tc.get("arguments", {})
                            if isinstance(args, dict):
                                args = json.dumps(args, ensure_ascii=False)
                            tool_calls.append({"id": f"call_{i}", "type": "function", "function": {"name": tc["name"], "arguments": args}})
                        except:
                            continue
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                        msg["content"] = re.sub(r'', '', content).strip()

            if "tool_call_id" in m:
                msg["tool_call_id"] = m["tool_call_id"]
            if "name" in m and role == "tool":
                msg["name"] = m["name"]
            messages.append(msg)

        has_tc = any(m.get("tool_calls") for m in messages)
        tc_count = sum(1 for m in messages if m.get("tool_calls"))
        task_type = "multi_tool" if tc_count > 1 else "single_tool" if has_tc else "no_tool"

        samples.append({
            "id": f"hermes_{idx:06d}",
            "source": "hermes",
            "messages": messages,
            "tools": tools,
            "metadata": {"task_type": task_type, "split": "train", "group_id": f"hermes_{idx // 10}", "env_type": "mixed"},
        })
    return samples


# ── ToolACE ───────────────────────────────────────────────────────────────────

def convert_toolace(data_path: str, max_samples: int, seed: int) -> list[dict]:
    fp = Path(data_path)
    with open(fp / "data.json") as f:
        raw = json.load(f)

    rng = random.Random(seed)
    if len(raw) > max_samples:
        raw = rng.sample(raw, max_samples)

    samples = []
    for idx, item in enumerate(raw):
        system = item.get("system", "")
        conversations = item.get("conversations", [])

        tools = []
        tools_match = re.search(r'\[.*\]', system, re.DOTALL)
        if tools_match:
            try:
                tools_raw = json.loads(tools_match.group())
                for t in tools_raw:
                    if "function" in t:
                        tools.append(t)
                    else:
                        tools.append({"type": "function", "function": t})
            except:
                pass

        messages = [{"role": "system", "content": system}]
        for conv in conversations:
            role = "user" if conv["from"] == "human" else "assistant"
            content = conv["value"]
            msg = {"role": role, "content": content}

            if role == "assistant":
                tc_match = re.findall(r'', content, re.DOTALL)
                if tc_match:
                    tool_calls = []
                    for i, tc_str in enumerate(tc_match):
                        try:
                            tc = json.loads(tc_str.strip())
                            args = tc.get("arguments", {})
                            if isinstance(args, dict):
                                args = json.dumps(args, ensure_ascii=False)
                            tool_calls.append({"id": f"call_{i}", "type": "function", "function": {"name": tc["name"], "arguments": args}})
                        except:
                            continue
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                        msg["content"] = re.sub(r'', '', content).strip()

            if role == "user" and "<tool_response>" in content:
                resp_match = re.findall(r'ݣ(.*?)</tool_response>', content, re.DOTALL)
                if resp_match:
                    msg["role"] = "tool"
                    msg["content"] = resp_match[0].strip()
                    msg["name"] = "tool"

            messages.append(msg)

        has_tc = any(m.get("tool_calls") for m in messages)
        tc_count = sum(1 for m in messages if m.get("tool_calls"))
        task_type = "multi_tool" if tc_count > 1 else "single_tool" if has_tc else "no_tool"

        samples.append({
            "id": f"toolace_{idx:06d}",
            "source": "toolace",
            "messages": messages,
            "tools": tools,
            "metadata": {"task_type": task_type, "split": "train", "group_id": f"toolace_{idx // 10}", "env_type": "mixed"},
        })
    return samples


# ── APIGen-MT ─────────────────────────────────────────────────────────────────

def convert_apigen(data_path: str, max_samples: int, seed: int) -> list[dict]:
    fp = Path(data_path)
    for f in fp.glob("*.json"):
        with open(f) as fh:
            raw = json.load(fh)
        break

    rng = random.Random(seed)
    if len(raw) > max_samples:
        raw = rng.sample(raw, max_samples)

    samples = []
    for idx, item in enumerate(raw):
        system = item.get("system", "")
        conversations = item.get("conversations", [])
        tools_raw = item.get("tools", [])

        tools = []
        for t in tools_raw:
            if "function" in t:
                tools.append(t)
            else:
                tools.append({"type": "function", "function": t})

        messages = [{"role": "system", "content": system}]
        for conv in conversations:
            role = "user" if conv["from"] == "human" else "assistant"
            content = conv["value"]
            msg = {"role": role, "content": content}

            if role == "assistant":
                tc_match = re.findall(r'', content, re.DOTALL)
                if tc_match:
                    tool_calls = []
                    for i, tc_str in enumerate(tc_match):
                        try:
                            tc = json.loads(tc_str.strip())
                            args = tc.get("arguments", {})
                            if isinstance(args, dict):
                                args = json.dumps(args, ensure_ascii=False)
                            tool_calls.append({"id": f"call_{i}", "type": "function", "function": {"name": tc["name"], "arguments": args}})
                        except:
                            continue
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                        msg["content"] = re.sub(r'', '', content).strip()

            if role == "user" and "<tool_response>" in content:
                resp_match = re.findall(r'ݣ(.*?)</tool_response>', content, re.DOTALL)
                if resp_match:
                    msg["role"] = "tool"
                    msg["content"] = resp_match[0].strip()
                    msg["name"] = "tool"

            messages.append(msg)

        has_tc = any(m.get("tool_calls") for m in messages)
        tc_count = sum(1 for m in messages if m.get("tool_calls"))
        task_type = "multi_tool" if tc_count > 1 else "single_tool" if has_tc else "no_tool"

        samples.append({
            "id": f"apigen_{idx:06d}",
            "source": "apigen",
            "messages": messages,
            "tools": tools,
            "metadata": {"task_type": task_type, "split": "train", "group_id": f"apigen_{idx // 10}", "env_type": "mixed"},
        })
    return samples


# ── Main ──────────────────────────────────────────────────────────────────────

CONVERTERS = {
    "xlam": convert_xlam,
    "toucan": convert_toucan,
    "hermes": convert_hermes,
    "toolace": convert_toolace,
    "apigen": convert_apigen,
}

DEFAULT_PATHS = {
    "xlam": PROJECT_ROOT / "data" / "xlam-function-calling-60k",
    "toucan": PROJECT_ROOT / "data" / "Toucan-1.5M" / "OSS",
    "hermes": PROJECT_ROOT / "data" / "hermes-agent-traces-chatml" / "data",
    "toolace": PROJECT_ROOT / "data" / "ToolACE",
    "apigen": PROJECT_ROOT / "data" / "APIGen-MT-5k",
}

DEFAULT_COUNTS = {
    "xlam": 35000,
    "toucan": 20000,
    "hermes": 10000,
    "toolace": 10000,
    "apigen": 5000,
}


def main():
    parser = argparse.ArgumentParser(description="Convert datasets to unified format")
    parser.add_argument("--sources", nargs="+", default=list(CONVERTERS.keys()), choices=list(CONVERTERS.keys()))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data" / "processed" / "by_source"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for source in args.sources:
        print(f"Converting {source}...")
        data_path = str(DEFAULT_PATHS[source])
        max_samples = DEFAULT_COUNTS[source]
        converter = CONVERTERS[source]

        samples = converter(data_path, max_samples, args.seed)
        output_file = output_dir / f"{source}.jsonl"

        with open(output_file, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        print(f"  {len(samples)} samples -> {output_file}")


if __name__ == "__main__":
    main()
