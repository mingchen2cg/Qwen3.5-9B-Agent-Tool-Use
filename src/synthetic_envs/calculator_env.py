"""Calculator synthetic environment.

Generates samples for arithmetic, unit conversion, and currency conversion.
Also includes no-tool samples where the model should answer directly.
"""

import json
import random
from typing import Callable

from .base_env import (
    BaseSyntheticEnv,
    build_assistant_message,
    build_system_message,
    build_tool_call_message,
    build_tool_response_message,
    build_user_message,
)


def _calc(a: float, op: str, b: float) -> float:
    if op == "+": return a + b
    if op == "-": return a - b
    if op == "*": return a * b
    if op == "/": return a / b if b != 0 else float("inf")
    if op == "**": return a ** b
    if op == "%": return a % b if b != 0 else float("inf")
    raise ValueError(f"Unknown op: {op}")


UNIT_CONVERSIONS = {
    ("km", "miles"): 0.621371,
    ("miles", "km"): 1.60934,
    ("kg", "lbs"): 2.20462,
    ("lbs", "kg"): 0.453592,
    ("celsius", "fahrenheit"): lambda c: c * 9 / 5 + 32,
    ("fahrenheit", "celsius"): lambda f: (f - 32) * 5 / 9,
    ("meters", "feet"): 3.28084,
    ("feet", "meters"): 0.3048,
    ("liters", "gallons"): 0.264172,
    ("gallons", "liters"): 3.78541,
}

CURRENCY_RATES = {
    ("USD", "CNY"): 7.25,
    ("CNY", "USD"): 0.138,
    ("EUR", "USD"): 1.08,
    ("USD", "EUR"): 0.926,
    ("GBP", "USD"): 1.27,
    ("USD", "GBP"): 0.787,
    ("JPY", "USD"): 0.0067,
    ("USD", "JPY"): 149.3,
}


class CalculatorEnv(BaseSyntheticEnv):
    env_type = "calculator"

    def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": "calculate",
                "description": "Perform a mathematical calculation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Math expression like '2 + 3 * 4'"}
                    },
                    "required": ["expression"],
                },
            },
            {
                "name": "unit_convert",
                "description": "Convert between units.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "from_unit": {"type": "string"},
                        "to_unit": {"type": "string"},
                    },
                    "required": ["value", "from_unit", "to_unit"],
                },
            },
            {
                "name": "currency_convert",
                "description": "Convert between currencies.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string", "description": "e.g. USD, CNY, EUR"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        ]

    def get_executor(self) -> dict[str, Callable]:
        return {
            "calculate": self._exec_calc,
            "unit_convert": self._exec_unit_convert,
            "currency_convert": self._exec_currency_convert,
        }

    def _exec_calc(self, expression: str) -> dict:
        try:
            allowed = set("0123456789+-*/.() **%")
            if all(c in allowed or c.isspace() for c in expression):
                result = eval(expression, {"__builtins__": {}}, {})
                return {"expression": expression, "result": round(result, 6)}
            return {"error": f"Invalid expression: {expression}"}
        except Exception as e:
            return {"error": str(e)}

    def _exec_unit_convert(self, value: float, from_unit: str, to_unit: str) -> dict:
        key = (from_unit.lower(), to_unit.lower())
        if key in UNIT_CONVERSIONS:
            rate = UNIT_CONVERSIONS[key]
            result = rate(value) if callable(rate) else value * rate
            return {"value": value, "from_unit": from_unit, "to_unit": to_unit, "result": round(result, 4)}
        return {"error": f"Unknown conversion: {from_unit} -> {to_unit}"}

    def _exec_currency_convert(self, amount: float, from_currency: str, to_currency: str) -> dict:
        key = (from_currency.upper(), to_currency.upper())
        if key in CURRENCY_RATES:
            result = amount * CURRENCY_RATES[key]
            return {"amount": amount, "from_currency": from_currency, "to_currency": to_currency, "result": round(result, 2)}
        return {"error": f"Unknown currency pair: {from_currency} -> {to_currency}"}

    def get_user_templates(self) -> list[dict]:
        ops = ["+", "-", "*", "/"]
        return [
            {
                "prompt": "Calculate {a} {op} {b}.",
                "placeholders": ["a", "op", "b"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "calculate", "arg_template": {"expression": "{a} {op} {b}"}}],
                "answer_template": "{a} {op} {b} = {observation}",
                "group_id_template": "calc_{a}_{op}_{b}",
            },
            {
                "prompt": "帮我算一下 {a} {op} {b} 等于多少。",
                "placeholders": ["a", "op", "b"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "calculate", "arg_template": {"expression": "{a} {op} {b}"}}],
                "answer_template": "计算结果：{observation}",
                "group_id_template": "calc_{a}_{op}_{b}",
            },
            {
                "prompt": "Convert {value} {from_unit} to {to_unit}.",
                "placeholders": ["value", "from_unit", "to_unit"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "unit_convert", "arg_template": {"value": "{value}", "from_unit": "{from_unit}", "to_unit": "{to_unit}"}}],
                "answer_template": "Conversion result: {observation}",
                "group_id_template": "unit_{from_unit}_{to_unit}",
            },
            {
                "prompt": "把 {value} {from_unit} 换算成 {to_unit}。",
                "placeholders": ["value", "from_unit", "to_unit"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "unit_convert", "arg_template": {"value": "{value}", "from_unit": "{from_unit}", "to_unit": "{to_unit}"}}],
                "answer_template": "换算结果：{observation}",
                "group_id_template": "unit_{from_unit}_{to_unit}",
            },
            {
                "prompt": "Convert {amount} {from_currency} to {to_currency}.",
                "placeholders": ["amount", "from_currency", "to_currency"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "currency_convert", "arg_template": {"amount": "{amount}", "from_currency": "{from_currency}", "to_currency": "{to_currency}"}}],
                "answer_template": "Currency conversion: {observation}",
                "group_id_template": "currency_{from_currency}_{to_currency}",
            },
            {
                "prompt": "帮我把 {amount} {from_currency} 兑换成 {to_currency}。",
                "placeholders": ["amount", "from_currency", "to_currency"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "currency_convert", "arg_template": {"amount": "{amount}", "from_currency": "{from_currency}", "to_currency": "{to_currency}"}}],
                "answer_template": "汇率换算结果：{observation}",
                "group_id_template": "currency_{from_currency}_{to_currency}",
            },
            {
                "prompt": "What is {a} squared?",
                "placeholders": ["a"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "calculate", "arg_template": {"expression": "{a} ** 2"}}],
                "answer_template": "{a}^2 = {observation}",
                "group_id_template": "calc_{a}_pow2",
            },
            {
                "prompt": "计算 {a} 的平方。",
                "placeholders": ["a"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "calculate", "arg_template": {"expression": "{a} ** 2"}}],
                "answer_template": "{a} 的平方 = {observation}",
                "group_id_template": "calc_{a}_pow2",
            },
        ]

    def generate_entities(self) -> dict:
        a = random.randint(1, 100)
        b = random.randint(1, 100)
        op = random.choice(["+", "-", "*", "/"])
        conv_pairs = random.choice(list(UNIT_CONVERSIONS.keys()))
        curr_pairs = random.choice(list(CURRENCY_RATES.keys()))
        return {
            "a": a, "b": b, "op": op,
            "value": round(random.uniform(1, 1000), 2),
            "from_unit": conv_pairs[0], "to_unit": conv_pairs[1],
            "amount": round(random.uniform(1, 10000), 2),
            "from_currency": curr_pairs[0], "to_currency": curr_pairs[1],
        }


if __name__ == "__main__":
    env = CalculatorEnv()
    for i, t in enumerate(env.get_user_templates()[:3]):
        s = env.generate_sample(t, env.generate_entities(), f"test_calc_{i:03d}")
        print(json.dumps(s, indent=2, ensure_ascii=False))
        print("---")
