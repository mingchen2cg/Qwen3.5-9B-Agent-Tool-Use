"""SQL-style table query synthetic environment."""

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

# Mock tables
MOCK_USERS = [
    {"user_id": f"U{i:04d}", "name": name, "email": f"{name.lower()}@example.com", "city": city, "created_at": random_date()}
    for i, (name, city) in enumerate([
        ("Alice", "Beijing"), ("Bob", "Shanghai"), ("Charlie", "Shenzhen"), ("Diana", "Guangzhou"),
        ("Eve", "Hangzhou"), ("Frank", "Chengdu"), ("Grace", "Wuhan"), ("Henry", "Nanjing"),
        ("Ivy", "Beijing"), ("Jack", "Shanghai"), ("Kate", "Shenzhen"), ("Leo", "Guangzhou"),
    ], start=1)
]

MOCK_PRODUCTS = [
    {"product_id": f"P{i:03d}", "name": name, "category": cat, "price": price, "stock": random.randint(0, 500)}
    for i, (name, cat, price) in enumerate([
        ("Wireless Earbuds", "Electronics", 49.99), ("Laptop Stand", "Electronics", 39.99),
        ("USB-C Cable", "Electronics", 12.99), ("Mechanical Keyboard", "Electronics", 89.99),
        ("Cotton T-Shirt", "Clothing", 19.99), ("Jeans Slim Fit", "Clothing", 49.99),
        ("Running Shoes", "Clothing", 89.99), ("Python Cookbook", "Books", 45.99),
        ("Clean Code", "Books", 39.99), ("Yoga Mat", "Sports", 29.99),
    ], start=1)
]

MOCK_ORDERS = [
    {"order_id": f"OD-{i:06d}", "user_id": random.choice(MOCK_USERS)["user_id"],
     "product_id": random.choice(MOCK_PRODUCTS)["product_id"],
     "quantity": random.randint(1, 5), "total": round(random.uniform(10, 500), 2),
     "status": random.choice(["pending", "shipped", "delivered"]),
     "order_date": random_date()}
    for i in range(1, 51)
]

MOCK_REVIEWS = [
    {"review_id": f"R{i:04d}", "user_id": random.choice(MOCK_USERS)["user_id"],
     "product_id": random.choice(MOCK_PRODUCTS)["product_id"],
     "rating": random.randint(1, 5), "comment": "Good product."}
    for i in range(1, 31)
]

TABLES = {
    "users": {"schema": "user_id, name, email, city, created_at", "data": MOCK_USERS},
    "products": {"schema": "product_id, name, category, price, stock", "data": MOCK_PRODUCTS},
    "orders": {"schema": "order_id, user_id, product_id, quantity, total, status, order_date", "data": MOCK_ORDERS},
    "reviews": {"schema": "review_id, user_id, product_id, rating, comment", "data": MOCK_REVIEWS},
}


class SqlEnv(BaseSyntheticEnv):
    env_type = "sql"

    def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": "list_tables",
                "description": "List all available tables.",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "describe_table",
                "description": "Get the schema of a table.",
                "parameters": {
                    "type": "object",
                    "properties": {"table_name": {"type": "string"}},
                    "required": ["table_name"],
                },
            },
            {
                "name": "execute_sql",
                "description": "Execute a read-only SQL query (SELECT only).",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "SQL SELECT statement"}},
                    "required": ["query"],
                },
            },
        ]

    def get_executor(self) -> dict[str, Callable]:
        return {
            "list_tables": self._exec_list_tables,
            "describe_table": self._exec_describe,
            "execute_sql": self._exec_sql,
        }

    def _exec_list_tables(self) -> dict:
        return {"tables": list(TABLES.keys())}

    def _exec_describe(self, table_name: str) -> dict:
        if table_name in TABLES:
            return {"table": table_name, "schema": TABLES[table_name]["schema"], "row_count": len(TABLES[table_name]["data"])}
        return {"error": f"Table '{table_name}' not found"}

    def _exec_sql(self, query: str) -> dict:
        q = query.strip().lower()
        if not q.startswith("select"):
            return {"error": "Only SELECT queries are allowed"}
        # Simple dispatcher for common patterns
        try:
            if "from users" in q:
                rows = MOCK_USERS
            elif "from products" in q:
                rows = MOCK_PRODUCTS
            elif "from orders" in q:
                rows = MOCK_ORDERS
            elif "from reviews" in q:
                rows = MOCK_REVIEWS
            else:
                return {"error": f"Unknown table in query", "query": query}
            # Basic filtering
            if "where" in q:
                if "city = 'beijing'" in q or 'city = "beijing"' in q:
                    rows = [r for r in rows if r.get("city", "").lower() == "beijing"]
                elif "status = 'delivered'" in q or 'status = "delivered"' in q:
                    rows = [r for r in rows if r.get("status", "").lower() == "delivered"]
                elif "status = 'pending'" in q or 'status = "pending"' in q:
                    rows = [r for r in rows if r.get("status", "").lower() == "pending"]
                elif "category = 'electronics'" in q or 'category = "electronics"' in q:
                    rows = [r for r in rows if r.get("category", "").lower() == "electronics"]
                elif "rating" in q and (">=" in q or ">" in q):
                    threshold = 4
                    for part in q.split():
                        if part.isdigit() and int(part) >= 1 and int(part) <= 5:
                            threshold = int(part)
                    rows = [r for r in rows if r.get("rating", 0) >= threshold]
            # Limit
            if "limit" in q:
                parts = q.split("limit")
                try:
                    n = int(parts[-1].strip().split()[0])
                    rows = rows[:n]
                except (ValueError, IndexError):
                    rows = rows[:10]
            else:
                rows = rows[:20]
            return {"query": query, "row_count": len(rows), "rows": rows}
        except Exception as e:
            return {"error": str(e), "query": query}

    def get_user_templates(self) -> list[dict]:
        return [
            {
                "prompt": "数据库里有哪些表？",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "list_tables", "arg_template": {}}],
                "answer_template": "数据库中的表：{observation}",
                "group_id_template": "sql_list_tables",
            },
            {
                "prompt": "What tables are available in the database?",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "list_tables", "arg_template": {}}],
                "answer_template": "Available tables: {observation}",
                "group_id_template": "sql_list_tables",
            },
            {
                "prompt": "帮我看看 {table_name} 表的结构。",
                "placeholders": ["table_name"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "describe_table", "arg_template": {"table_name": "{table_name}"}}],
                "answer_template": "{table_name} 表结构：{observation}",
                "group_id_template": "sql_desc_{table_name}",
            },
            {
                "prompt": "Describe the {table_name} table.",
                "placeholders": ["table_name"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "describe_table", "arg_template": {"table_name": "{table_name}"}}],
                "answer_template": "Table {table_name} schema: {observation}",
                "group_id_template": "sql_desc_{table_name}",
            },
            {
                "prompt": "查询所有北京的用户。",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "execute_sql", "arg_template": {"query": "SELECT * FROM users WHERE city = 'Beijing'"}}],
                "answer_template": "查询结果：{observation}",
                "group_id_template": "sql_users_beijing",
            },
            {
                "prompt": "Find all users in Beijing.",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "execute_sql", "arg_template": {"query": "SELECT * FROM users WHERE city = 'Beijing'"}}],
                "answer_template": "Query results: {observation}",
                "group_id_template": "sql_users_beijing",
            },
            {
                "prompt": "查询 Electronics 类别的所有商品。",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "execute_sql", "arg_template": {"query": "SELECT * FROM products WHERE category = 'Electronics'"}}],
                "answer_template": "Electronics 类别商品：{observation}",
                "group_id_template": "sql_products_electronics",
            },
            {
                "prompt": "Show all products in the Electronics category.",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "execute_sql", "arg_template": {"query": "SELECT * FROM products WHERE category = 'Electronics'"}}],
                "answer_template": "Electronics products: {observation}",
                "group_id_template": "sql_products_electronics",
            },
            {
                "prompt": "查询所有已发货的订单。",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "execute_sql", "arg_template": {"query": "SELECT * FROM orders WHERE status = 'shipped'"}}],
                "answer_template": "已发货订单：{observation}",
                "group_id_template": "sql_orders_shipped",
            },
            {
                "prompt": "List all delivered orders.",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "execute_sql", "arg_template": {"query": "SELECT * FROM orders WHERE status = 'delivered'"}}],
                "answer_template": "Delivered orders: {observation}",
                "group_id_template": "sql_orders_delivered",
            },
            {
                "prompt": "查询评分 4 分以上的评价。",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "execute_sql", "arg_template": {"query": "SELECT * FROM reviews WHERE rating >= 4"}}],
                "answer_template": "高评分评价：{observation}",
                "group_id_template": "sql_reviews_high",
            },
            {
                "prompt": "Show reviews with rating >= 4.",
                "placeholders": [],
                "task_type": "single_tool",
                "tool_calls": [{"name": "execute_sql", "arg_template": {"query": "SELECT * FROM reviews WHERE rating >= 4"}}],
                "answer_template": "High-rated reviews: {observation}",
                "group_id_template": "sql_reviews_high",
            },
        ]

    def generate_entities(self) -> dict:
        return {"table_name": random.choice(list(TABLES.keys()))}


if __name__ == "__main__":
    env = SqlEnv()
    for i, t in enumerate(env.get_user_templates()[:3]):
        s = env.generate_sample(t, env.generate_entities(), f"test_sql_{i:03d}")
        print(json.dumps(s, indent=2, ensure_ascii=False))
        print("---")
