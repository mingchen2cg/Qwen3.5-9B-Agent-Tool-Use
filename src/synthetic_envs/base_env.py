"""Base class for synthetic tool environments."""

import json
import random
import string
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any, Callable


SYSTEM_PROMPT = "You are a helpful assistant that can call tools when needed."


def generate_id(prefix: str, num: int, width: int = 6) -> str:
    """Generate a formatted ID like OD-000001."""
    return f"{prefix}-{num:0{width}d}"


def random_string(length: int = 8) -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=length))


def random_datetime(start: datetime = None, end: datetime = None) -> str:
    if start is None:
        start = datetime(2025, 1, 1)
    if end is None:
        end = datetime(2026, 5, 19)
    delta = end - start
    random_seconds = random.randint(0, int(delta.total_seconds()))
    dt = start + timedelta(seconds=random_seconds)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def random_date(start: datetime = None, end: datetime = None) -> str:
    if start is None:
        start = datetime(2025, 1, 1)
    if end is None:
        end = datetime(2026, 5, 19)
    delta = end - start
    random_days = random.randint(0, delta.days)
    dt = start + timedelta(days=random_days)
    return dt.strftime("%Y-%m-%d")


def build_tool_call_message(name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{"name": name, "arguments": arguments}],
    }


def build_tool_response_message(name: str, content: Any) -> dict:
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    return {"role": "tool", "name": name, "content": content}


def build_assistant_message(content: str) -> dict:
    return {"role": "assistant", "content": content}


def build_user_message(content: str) -> dict:
    return {"role": "user", "content": content}


def build_system_message(content: str = SYSTEM_PROMPT) -> dict:
    return {"role": "system", "content": content}


class BaseSyntheticEnv(ABC):
    """Base class for all synthetic tool environments."""

    env_type: str = "base"

    @abstractmethod
    def get_tool_schemas(self) -> list[dict]:
        """Return tool schema definitions."""

    @abstractmethod
    def get_executor(self) -> dict[str, Callable]:
        """Return mapping of tool_name -> executor function."""

    @abstractmethod
    def get_user_templates(self) -> list[dict]:
        """Return user request templates.

        Each template is a dict with:
          - prompt: str (with {placeholders})
          - placeholders: list of entity field names
          - task_type: str (single_tool, multi_tool, error_recovery, no_tool)
          - tool_calls: list of {name, arg_template} describing expected tool calls
        """

    @abstractmethod
    def generate_entities(self) -> dict:
        """Generate random entities for one sample."""

    def execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Execute a tool and return the observation as string."""
        executors = self.get_executor()
        if tool_name not in executors:
            return json.dumps({"error": f"Tool '{tool_name}' not found"}, ensure_ascii=False)
        result = executors[tool_name](**arguments)
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False)
        return result

    def generate_sample(
        self,
        template: dict,
        entities: dict,
        sample_id: str,
        split: str = "train",
    ) -> dict:
        """Generate a single sample from a template and entities.

        Override this method for complex multi-turn or error scenarios.
        Default implementation handles single-tool-call cases.
        """
        prompt = template["prompt"].format(**entities)
        tools = self.get_tool_schemas()

        messages = [build_system_message(), build_user_message(prompt)]

        # Build tool calls
        tool_calls = []
        for tc in template.get("tool_calls", []):
            args = {}
            for k, v in tc["arg_template"].items():
                if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
                    key = v.strip("{}")
                    args[k] = entities.get(key, v)
                else:
                    args[k] = v
            tool_calls.append((tc["name"], args))

        # Single tool call path
        if len(tool_calls) == 1:
            tc_name, tc_args = tool_calls[0]
            messages.append(build_tool_call_message(tc_name, tc_args))
            observation = self.execute_tool(tc_name, tc_args)
            messages.append(build_tool_response_message(tc_name, observation))

            # Build final answer
            final_answer = template.get("answer_template", "Here is the result: {observation}")
            if isinstance(observation, str):
                try:
                    obs_data = json.loads(observation)
                except (json.JSONDecodeError, TypeError):
                    obs_data = observation
            else:
                obs_data = observation
            final_answer = final_answer.format(observation=observation, **entities)
            messages.append(build_assistant_message(final_answer))

        group_id = template.get("group_id_template", "{sample_id}").format(**entities, sample_id=sample_id)

        return {
            "id": sample_id,
            "source": "synthetic",
            "messages": messages,
            "tools": tools,
            "metadata": {
                "task_type": template.get("task_type", "single_tool"),
                "split": split,
                "group_id": group_id,
                "env_type": self.env_type,
            },
        }

    def validate_sample(self, sample: dict) -> list[str]:
        """Validate a single sample. Returns list of errors (empty = pass)."""
        errors = []

        # Check required fields
        for field in ("id", "source", "messages", "tools", "metadata"):
            if field not in sample:
                errors.append(f"Missing required field: {field}")

        if "messages" not in sample:
            return errors

        messages = sample["messages"]
        tools = sample.get("tools", [])
        tool_names = {t["name"] for t in tools}
        valid_roles = {"system", "user", "assistant", "tool"}

        for i, msg in enumerate(messages):
            role = msg.get("role")
            if role not in valid_roles:
                errors.append(f"Message {i}: invalid role '{role}'")

            if role == "tool":
                if "name" not in msg:
                    errors.append(f"Message {i}: tool message missing 'name'")
                elif msg["name"] not in tool_names:
                    errors.append(f"Message {i}: tool '{msg['name']}' not in tools list")

            if role == "assistant" and "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    if "name" not in tc:
                        errors.append(f"Message {i}: tool_call missing 'name'")
                    elif tc["name"] not in tool_names:
                        errors.append(f"Message {i}: tool_call '{tc['name']}' not in tools list")
                    if "arguments" not in tc:
                        errors.append(f"Message {i}: tool_call missing 'arguments'")
                    elif not isinstance(tc["arguments"], dict):
                        errors.append(f"Message {i}: tool_call arguments is not a dict")

        # Check tool schema validity
        for tool in tools:
            if "name" not in tool:
                errors.append("Tool missing 'name'")
            if "parameters" not in tool:
                errors.append(f"Tool '{tool.get('name', '?')}' missing 'parameters'")

        return errors

    def batch_generate(
        self,
        num_samples: int,
        split_ratio: dict[str, float] = None,
    ) -> dict[str, list[dict]]:
        """Generate a batch of samples with train/validation/eval split.

        Args:
            num_samples: total number of samples to generate
            split_ratio: e.g. {"train": 0.9, "validation": 0.05, "eval": 0.05}

        Returns:
            dict mapping split name -> list of samples
        """
        if split_ratio is None:
            split_ratio = {"train": 0.9, "validation": 0.05, "eval": 0.05}

        templates = self.get_user_templates()
        if not templates:
            return {k: [] for k in split_ratio}

        # Generate all entities first, then assign splits by entity ranges
        all_samples = []
        for i in range(num_samples):
            template = templates[i % len(templates)]
            entities = self.generate_entities()
            sample_id = f"synthetic_{self.env_type}_{i:06d}"
            # Temporarily mark all as train, will reassign later
            sample = self.generate_sample(template, entities, sample_id, split="train")
            all_samples.append(sample)

        # Split by index ranges (entity-based splitting)
        train_end = int(num_samples * split_ratio.get("train", 0.9))
        val_end = train_end + int(num_samples * split_ratio.get("validation", 0.05))

        result = {"train": [], "validation": [], "eval": []}
        for i, sample in enumerate(all_samples):
            if i < train_end:
                sample["metadata"]["split"] = "train"
                result["train"].append(sample)
            elif i < val_end:
                sample["metadata"]["split"] = "validation"
                result["validation"].append(sample)
            else:
                sample["metadata"]["split"] = "eval"
                result["eval"].append(sample)

        return result
