"""Order status synthetic environment.

Generates samples for order lookup, status tracking, and order details.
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
    random_datetime,
    random_string,
)

ORDER_STATUSES = ["pending", "paid", "processing", "shipped", "delivered", "cancelled", "refunded"]

PRODUCT_NAMES = [
    "Wireless Bluetooth Headphones", "USB-C Charging Cable", "Mechanical Keyboard",
    "Laptop Stand", "Webcam HD 1080p", "Mouse Pad XL", "Portable SSD 1TB",
    "Monitor 27 inch", "Phone Case", "Screen Protector", "Power Bank 20000mAh",
    "HDMI Cable 2m", "Desk Lamp LED", "Ergonomic Chair", "Noise Cancelling Earbuds",
]

CITIES = ["Beijing", "Shanghai", "Shenzhen", "Guangzhou", "Hangzhou", "Chengdu", "Wuhan", "Nanjing"]

USER_NAMES = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry"]


def _generate_order(order_num: int) -> dict:
    """Generate a single mock order."""
    order_id = generate_id("OD", order_num)
    user_id = f"U{random.randint(1000, 9999)}"
    status = random.choice(ORDER_STATUSES)

    created = random_datetime()
    paid = random_datetime() if status in ("paid", "processing", "shipped", "delivered") else None
    shipped = random_datetime() if status in ("shipped", "delivered") else None
    delivered = random_datetime() if status == "delivered" else None

    num_items = random.randint(1, 4)
    items = []
    total = 0.0
    for _ in range(num_items):
        name = random.choice(PRODUCT_NAMES)
        qty = random.randint(1, 3)
        price = round(random.uniform(9.99, 299.99), 2)
        items.append({"name": name, "quantity": qty, "unit_price": price})
        total += qty * price

    return {
        "order_id": order_id,
        "user_id": user_id,
        "status": status,
        "created_at": created,
        "paid_at": paid,
        "shipped_at": shipped,
        "delivered_at": delivered,
        "shipping_address": f"{random.randint(1, 999)} {random.choice(['Main St', 'Oak Ave', 'Pine Rd', 'Elm Blvd'])}, {random.choice(CITIES)}",
        "items": items,
        "total_amount": round(total, 2),
    }


class OrderEnv(BaseSyntheticEnv):
    env_type = "order"

    def __init__(self):
        self._db: dict[str, dict] = {}
        self._build_db()

    def _build_db(self):
        for i in range(1, 501):
            order = _generate_order(i)
            self._db[order["order_id"]] = order

    def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": "get_order_status",
                "description": "Get the current status and logistics info for an order.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "The order ID, e.g. OD-000123"}
                    },
                    "required": ["order_id"],
                },
            },
            {
                "name": "get_order_details",
                "description": "Get full details of an order including items, shipping address, and total.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "The order ID"}
                    },
                    "required": ["order_id"],
                },
            },
            {
                "name": "list_user_orders",
                "description": "List all orders for a given user.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "string", "description": "The user ID"}
                    },
                    "required": ["user_id"],
                },
            },
        ]

    def get_executor(self) -> dict[str, Callable]:
        return {
            "get_order_status": self._exec_get_order_status,
            "get_order_details": self._exec_get_order_details,
            "list_user_orders": self._exec_list_user_orders,
        }

    def _exec_get_order_status(self, order_id: str) -> dict:
        order = self._db.get(order_id)
        if not order:
            return {"error": f"Order {order_id} not found"}
        return {
            "order_id": order["order_id"],
            "status": order["status"],
            "created_at": order["created_at"],
            "paid_at": order["paid_at"],
            "shipped_at": order["shipped_at"],
            "delivered_at": order["delivered_at"],
        }

    def _exec_get_order_details(self, order_id: str) -> dict:
        order = self._db.get(order_id)
        if not order:
            return {"error": f"Order {order_id} not found"}
        return order

    def _exec_list_user_orders(self, user_id: str) -> dict:
        orders = [o for o in self._db.values() if o["user_id"] == user_id]
        if not orders:
            return {"user_id": user_id, "orders": [], "total_count": 0}
        return {
            "user_id": user_id,
            "orders": [
                {"order_id": o["order_id"], "status": o["status"], "total_amount": o["total_amount"]}
                for o in orders
            ],
            "total_count": len(orders),
        }

    def get_user_templates(self) -> list[dict]:
        return [
            {
                "prompt": "帮我查一下订单 {order_id} 的物流状态。",
                "placeholders": ["order_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_order_status", "arg_template": {"order_id": "{order_id}"}}],
                "answer_template": "订单 {order_id} 当前状态为 {observation}。",
                "group_id_template": "order_entity_{order_id}",
            },
            {
                "prompt": "What is the current status of order {order_id}?",
                "placeholders": ["order_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_order_status", "arg_template": {"order_id": "{order_id}"}}],
                "answer_template": "Order {order_id} status: {observation}",
                "group_id_template": "order_entity_{order_id}",
            },
            {
                "prompt": "我想看看订单 {order_id} 的完整信息，包括商品和收货地址。",
                "placeholders": ["order_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_order_details", "arg_template": {"order_id": "{order_id}"}}],
                "answer_template": "订单 {order_id} 的详细信息如下：{observation}",
                "group_id_template": "order_entity_{order_id}",
            },
            {
                "prompt": "Show me all details for order {order_id}.",
                "placeholders": ["order_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_order_details", "arg_template": {"order_id": "{order_id}"}}],
                "answer_template": "Here are the full details for order {order_id}: {observation}",
                "group_id_template": "order_entity_{order_id}",
            },
            {
                "prompt": "帮我查一下用户 {user_id} 的所有订单。",
                "placeholders": ["user_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "list_user_orders", "arg_template": {"user_id": "{user_id}"}}],
                "answer_template": "用户 {user_id} 的订单列表：{observation}",
                "group_id_template": "user_entity_{user_id}",
            },
            {
                "prompt": "List all orders placed by user {user_id}.",
                "placeholders": ["user_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "list_user_orders", "arg_template": {"user_id": "{user_id}"}}],
                "answer_template": "Orders for user {user_id}: {observation}",
                "group_id_template": "user_entity_{user_id}",
            },
            {
                "prompt": "订单 {order_id} 发货了吗？",
                "placeholders": ["order_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_order_status", "arg_template": {"order_id": "{order_id}"}}],
                "answer_template": "根据查询结果，订单 {order_id} 的状态信息：{observation}",
                "group_id_template": "order_entity_{order_id}",
            },
            {
                "prompt": "Has order {order_id} been shipped yet?",
                "placeholders": ["order_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_order_status", "arg_template": {"order_id": "{order_id}"}}],
                "answer_template": "Order {order_id} shipping status: {observation}",
                "group_id_template": "order_entity_{order_id}",
            },
            {
                "prompt": "订单 {order_id} 总共花了多少钱？",
                "placeholders": ["order_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_order_details", "arg_template": {"order_id": "{order_id}"}}],
                "answer_template": "订单 {order_id} 的金额信息：{observation}",
                "group_id_template": "order_entity_{order_id}",
            },
            {
                "prompt": "How much did I spend on order {order_id}?",
                "placeholders": ["order_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_order_details", "arg_template": {"order_id": "{order_id}"}}],
                "answer_template": "Order {order_id} cost details: {observation}",
                "group_id_template": "order_entity_{order_id}",
            },
        ]

    def generate_entities(self) -> dict:
        order = random.choice(list(self._db.values()))
        return {
            "order_id": order["order_id"],
            "user_id": order["user_id"],
        }


if __name__ == "__main__":
    env = OrderEnv()
    templates = env.get_user_templates()
    for i in range(3):
        t = templates[i]
        e = env.generate_entities()
        sample = env.generate_sample(t, e, f"test_order_{i:03d}")
        print(json.dumps(sample, indent=2, ensure_ascii=False))
        print("---")
