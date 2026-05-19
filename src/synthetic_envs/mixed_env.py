"""Multi-tool mixed environment.

Generates samples requiring 2-3 chained tool calls across different tool families.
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
    generate_id,
    random_date,
)

# Simplified shared mock data for multi-tool scenarios
MOCK_ORDERS = {
    f"OD-{i:06d}": {
        "order_id": f"OD-{i:06d}",
        "user_id": f"U{random.randint(1000, 9999)}",
        "product_id": f"PRD-{random.randint(1, 100):06d}",
        "status": random.choice(["pending", "paid", "shipped", "delivered"]),
        "total_amount": round(random.uniform(10, 500), 2),
        "quantity": random.randint(1, 3),
    }
    for i in range(1, 201)
}

MOCK_PRODUCTS = {
    f"PRD-{i:06d}": {
        "product_id": f"PRD-{i:06d}",
        "name": name,
        "category": cat,
        "price": price,
        "stock": random.randint(0, 200),
    }
    for i, (name, cat, price) in enumerate([
        ("Wireless Earbuds", "Electronics", 49.99), ("Laptop Stand", "Electronics", 39.99),
        ("USB-C Cable", "Electronics", 12.99), ("Mechanical Keyboard", "Electronics", 89.99),
        ("Cotton T-Shirt", "Clothing", 19.99), ("Running Shoes", "Clothing", 89.99),
        ("Python Cookbook", "Books", 45.99), ("Yoga Mat", "Sports", 29.99),
    ] * 13, start=1)
}

MOCK_EVENTS = {
    f"EVT-{i:06d}": {
        "event_id": f"EVT-{i:06d}",
        "title": title,
        "start_time": f"2026-05-{random.randint(20, 30):02d} {random.randint(9, 17):02d}:00",
        "end_time": f"2026-05-{random.randint(20, 30):02d} {random.randint(10, 18):02d}:00",
        "location": random.choice(["Room A", "Room B", "Online"]),
    }
    for i, title in enumerate([
        "Team Standup", "Client Meeting", "Code Review", "Sprint Planning",
        "Demo Day", "Workshop", "Interview", "All Hands",
    ] * 10, start=1)
}


class MixedEnv(BaseSyntheticEnv):
    env_type = "mixed"

    def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": "get_order_status",
                "description": "Get the current status of an order.",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
            },
            {
                "name": "get_product_details",
                "description": "Get product details by product ID.",
                "parameters": {"type": "object", "properties": {"product_id": {"type": "string"}}, "required": ["product_id"]},
            },
            {
                "name": "check_stock",
                "description": "Check stock for a product.",
                "parameters": {"type": "object", "properties": {"product_id": {"type": "string"}}, "required": ["product_id"]},
            },
            {
                "name": "calculate",
                "description": "Perform a math calculation.",
                "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
            },
            {
                "name": "get_events",
                "description": "Get events on a date.",
                "parameters": {"type": "object", "properties": {"date": {"type": "string"}}, "required": ["date"]},
            },
            {
                "name": "create_event",
                "description": "Create a calendar event.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "start_time": {"type": "string"},
                        "end_time": {"type": "string"},
                        "location": {"type": "string"},
                    },
                    "required": ["title", "start_time", "end_time"],
                },
            },
            {
                "name": "search_products",
                "description": "Search products by keyword.",
                "parameters": {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]},
            },
        ]

    def get_executor(self) -> dict[str, Callable]:
        return {
            "get_order_status": self._exec_order_status,
            "get_product_details": self._exec_product_details,
            "check_stock": self._exec_check_stock,
            "calculate": self._exec_calc,
            "get_events": self._exec_get_events,
            "create_event": self._exec_create_event,
            "search_products": self._exec_search,
        }

    def _exec_order_status(self, order_id: str) -> dict:
        o = MOCK_ORDERS.get(order_id)
        if o:
            return {"order_id": o["order_id"], "status": o["status"], "product_id": o["product_id"], "quantity": o["quantity"]}
        return {"error": f"Order {order_id} not found"}

    def _exec_product_details(self, product_id: str) -> dict:
        p = MOCK_PRODUCTS.get(product_id)
        return p if p else {"error": f"Product {product_id} not found"}

    def _exec_check_stock(self, product_id: str) -> dict:
        p = MOCK_PRODUCTS.get(product_id)
        if p:
            return {"product_id": product_id, "stock": p["stock"], "in_stock": p["stock"] > 0}
        return {"error": f"Product {product_id} not found"}

    def _exec_calc(self, expression: str) -> dict:
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return {"expression": expression, "result": round(result, 2)}
        except Exception as e:
            return {"error": str(e)}

    def _exec_get_events(self, date: str) -> dict:
        events = [e for e in MOCK_EVENTS.values() if e["start_time"].startswith(date)]
        return {"date": date, "events": events, "count": len(events)}

    def _exec_create_event(self, title: str, start_time: str, end_time: str, location: str = "") -> dict:
        eid = f"EVT-{len(MOCK_EVENTS) + 1:06d}"
        ev = {"event_id": eid, "title": title, "start_time": start_time, "end_time": end_time, "location": location or "TBD"}
        MOCK_EVENTS[eid] = ev
        return {"status": "created", "event": ev}

    def _exec_search(self, keyword: str) -> dict:
        kw = keyword.lower()
        results = [p for p in MOCK_PRODUCTS.values() if kw in p["name"].lower()]
        return {"count": len(results), "products": results[:10]}

    def get_user_templates(self) -> list[dict]:
        return [
            # Chain: get order -> get product details -> report
            {
                "prompt": "帮我查一下订单 {order_id} 买了什么商品，以及商品的详细信息。",
                "placeholders": ["order_id"],
                "task_type": "multi_tool",
                "tool_calls": [
                    {"name": "get_order_status", "arg_template": {"order_id": "{order_id}"}},
                    {"name": "get_product_details", "arg_template": {"product_id": "{product_id}"}},
                ],
                "answer_template": "订单 {order_id} 购买了以下商品：{observation}",
                "group_id_template": "mixed_order_{order_id}",
                "chain": True,
            },
            # Chain: get order -> check stock -> report
            {
                "prompt": "For order {order_id}, check if the product is still in stock.",
                "placeholders": ["order_id"],
                "task_type": "multi_tool",
                "tool_calls": [
                    {"name": "get_order_status", "arg_template": {"order_id": "{order_id}"}},
                    {"name": "check_stock", "arg_template": {"product_id": "{product_id}"}},
                ],
                "answer_template": "Order {order_id} stock check: {observation}",
                "group_id_template": "mixed_order_{order_id}",
                "chain": True,
            },
            # Chain: search product -> calculate total
            {
                "prompt": "帮我搜索 earbuds，然后算一下买 3 个要多少钱。",
                "placeholders": [],
                "task_type": "multi_tool",
                "tool_calls": [
                    {"name": "search_products", "arg_template": {"keyword": "earbuds"}},
                    {"name": "calculate", "arg_template": {"expression": "{price} * 3"}},
                ],
                "answer_template": "搜索结果和价格计算：{observation}",
                "group_id_template": "mixed_search_earbuds",
                "chain": True,
            },
            # Chain: get events -> create event (check no conflict)
            {
                "prompt": "看看 2026-05-25 有什么安排，然后帮我创建一个 14:00-15:00 的会议。",
                "placeholders": [],
                "task_type": "multi_tool",
                "tool_calls": [
                    {"name": "get_events", "arg_template": {"date": "2026-05-25"}},
                    {"name": "create_event", "arg_template": {"title": "Team Meeting", "start_time": "2026-05-25 14:00", "end_time": "2026-05-25 15:00"}},
                ],
                "answer_template": "日程查询和会议创建结果：{observation}",
                "group_id_template": "mixed_calendar_20260525",
                "chain": True,
            },
            {
                "prompt": "Check my schedule on 2026-05-26, then create a meeting from 10:00 to 11:00.",
                "placeholders": [],
                "task_type": "multi_tool",
                "tool_calls": [
                    {"name": "get_events", "arg_template": {"date": "2026-05-26"}},
                    {"name": "create_event", "arg_template": {"title": "Review Meeting", "start_time": "2026-05-26 10:00", "end_time": "2026-05-26 11:00"}},
                ],
                "answer_template": "Schedule and meeting creation: {observation}",
                "group_id_template": "mixed_calendar_20260526",
                "chain": True,
            },
        ]

    def generate_sample(self, template: dict, entities: dict, sample_id: str, split: str = "train") -> dict:
        """Override to handle multi-step chained tool calls."""
        prompt = template["prompt"]
        # Fill placeholders that are in entities
        for k, v in entities.items():
            prompt = prompt.replace("{" + k + "}", str(v))

        tools = self.get_tool_schemas()
        messages = [build_system_message(), build_user_message(prompt)]

        chain = template.get("chain", False)
        tool_calls_spec = template.get("tool_calls", [])

        if chain and len(tool_calls_spec) >= 2:
            # Execute first tool call
            tc1 = tool_calls_spec[0]
            args1 = {}
            for k, v in tc1["arg_template"].items():
                if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
                    key = v.strip("{}")
                    args1[k] = entities.get(key, v)
                else:
                    args1[k] = v

            messages.append(build_tool_call_message(tc1["name"], args1))
            obs1 = self.execute_tool(tc1["name"], args1)
            messages.append(build_tool_response_message(tc1["name"], obs1))

            # Parse first observation to get values for second call
            try:
                obs1_data = json.loads(obs1) if isinstance(obs1, str) else obs1
            except (json.JSONDecodeError, TypeError):
                obs1_data = {}

            # Execute second tool call, potentially using data from first
            tc2 = tool_calls_spec[1]
            args2 = {}
            for k, v in tc2["arg_template"].items():
                if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
                    key = v.strip("{}")
                    if key in entities:
                        args2[k] = entities[key]
                    elif key in obs1_data:
                        args2[k] = obs1_data[key]
                    else:
                        args2[k] = v
                else:
                    args2[k] = v

            messages.append(build_tool_call_message(tc2["name"], args2))
            obs2 = self.execute_tool(tc2["name"], args2)
            messages.append(build_tool_response_message(tc2["name"], obs2))

            final_answer = template.get("answer_template", "Here are the results.")
            final_answer = final_answer.replace("{observation}", f"Step 1: {obs1}\nStep 2: {obs2}")
            for k, v in entities.items():
                final_answer = final_answer.replace("{" + k + "}", str(v))
            messages.append(build_assistant_message(final_answer))
        else:
            # Fallback to single tool call
            return super().generate_sample(template, entities, sample_id, split)

        group_id = template.get("group_id_template", "{sample_id}").format(**entities, sample_id=sample_id)
        return {
            "id": sample_id,
            "source": "synthetic",
            "messages": messages,
            "tools": tools,
            "metadata": {
                "task_type": template.get("task_type", "multi_tool"),
                "split": split,
                "group_id": group_id,
                "env_type": self.env_type,
            },
        }

    def generate_entities(self) -> dict:
        order = random.choice(list(MOCK_ORDERS.values()))
        return {
            "order_id": order["order_id"],
            "product_id": order["product_id"],
            "price": MOCK_PRODUCTS.get(order["product_id"], {}).get("price", 49.99),
        }


if __name__ == "__main__":
    env = MixedEnv()
    for i, t in enumerate(env.get_user_templates()[:3]):
        s = env.generate_sample(t, env.generate_entities(), f"test_mixed_{i:03d}")
        print(json.dumps(s, indent=2, ensure_ascii=False))
        print("---")
