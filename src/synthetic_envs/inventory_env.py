"""Product inventory search synthetic environment."""

import json
import random
from typing import Callable

from .base_env import BaseSyntheticEnv, build_system_message, build_user_message, build_tool_call_message, build_tool_response_message, build_assistant_message, generate_id

CATEGORIES = ["Electronics", "Clothing", "Books", "Home & Garden", "Sports", "Food", "Toys", "Beauty"]

PRODUCTS = [
    ("Wireless Earbuds", "Electronics", 49.99), ("Laptop Stand", "Electronics", 39.99),
    ("USB-C Cable", "Electronics", 12.99), ("Mechanical Keyboard", "Electronics", 89.99),
    ("Monitor 27 inch", "Electronics", 299.99), ("Webcam HD", "Electronics", 59.99),
    ("Portable SSD 1TB", "Electronics", 79.99), ("Power Bank", "Electronics", 34.99),
    ("Cotton T-Shirt", "Clothing", 19.99), ("Jeans Slim Fit", "Clothing", 49.99),
    ("Running Shoes", "Clothing", 89.99), ("Winter Jacket", "Clothing", 129.99),
    ("Silk Scarf", "Clothing", 29.99), ("Leather Belt", "Clothing", 24.99),
    ("Python Cookbook", "Books", 45.99), ("Clean Code", "Books", 39.99),
    ("Design Patterns", "Books", 49.99), ("ML Engineering", "Books", 55.99),
    ("Desk Lamp LED", "Home & Garden", 29.99), ("Ergonomic Chair", "Home & Garden", 299.99),
    ("Plant Pot Ceramic", "Home & Garden", 15.99), ("Air Purifier", "Home & Garden", 149.99),
    ("Yoga Mat", "Sports", 29.99), ("Dumbbell Set", "Sports", 69.99),
    ("Tennis Racket", "Sports", 89.99), ("Water Bottle", "Sports", 14.99),
    ("Organic Coffee", "Food", 18.99), ("Protein Bar Box", "Food", 34.99),
    ("Green Tea", "Food", 12.99), ("Dark Chocolate", "Food", 9.99),
]

WAREHOUSSES = ["Beijing WH", "Shanghai WH", "Guangzhou WH", "Chengdu WH"]


def _build_mock_db(n: int = 200) -> list[dict]:
    db = []
    for i in range(1, n + 1):
        name, cat, base_price = random.choice(PRODUCTS)
        price = round(base_price * random.uniform(0.8, 1.2), 2)
        stock = random.randint(0, 500)
        db.append({
            "product_id": f"PRD-{i:06d}",
            "name": name,
            "category": cat,
            "price": price,
            "stock": stock,
            "warehouse": random.choice(WAREHOUSSES),
            "description": f"High quality {name.lower()} for everyday use.",
        })
    return db


class InventoryEnv(BaseSyntheticEnv):
    env_type = "inventory"

    def __init__(self):
        self._db = _build_mock_db(200)

    def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": "search_products",
                "description": "Search products by keyword, category, or price range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keyword": {"type": "string", "description": "Search keyword"},
                        "category": {"type": "string", "description": "Product category"},
                        "min_price": {"type": "number"},
                        "max_price": {"type": "number"},
                    },
                },
            },
            {
                "name": "get_product_details",
                "description": "Get full details of a product by ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"product_id": {"type": "string"}},
                    "required": ["product_id"],
                },
            },
            {
                "name": "check_stock",
                "description": "Check stock availability for a product.",
                "parameters": {
                    "type": "object",
                    "properties": {"product_id": {"type": "string"}},
                    "required": ["product_id"],
                },
            },
        ]

    def get_executor(self) -> dict[str, Callable]:
        return {
            "search_products": self._exec_search,
            "get_product_details": self._exec_details,
            "check_stock": self._exec_check_stock,
        }

    def _exec_search(self, keyword: str = None, category: str = None, min_price: float = None, max_price: float = None) -> dict:
        results = self._db
        if keyword:
            kw = keyword.lower()
            results = [p for p in results if kw in p["name"].lower() or kw in p["description"].lower()]
        if category:
            results = [p for p in results if p["category"].lower() == category.lower()]
        if min_price is not None:
            results = [p for p in results if p["price"] >= min_price]
        if max_price is not None:
            results = [p for p in results if p["price"] <= max_price]
        return {"count": len(results), "products": [{k: v for k, v in p.items() if k != "description"} for p in results[:20]]}

    def _exec_details(self, product_id: str) -> dict:
        for p in self._db:
            if p["product_id"] == product_id:
                return p
        return {"error": f"Product {product_id} not found"}

    def _exec_check_stock(self, product_id: str) -> dict:
        for p in self._db:
            if p["product_id"] == product_id:
                return {"product_id": product_id, "stock": p["stock"], "warehouse": p["warehouse"], "in_stock": p["stock"] > 0}
        return {"error": f"Product {product_id} not found"}

    def get_user_templates(self) -> list[dict]:
        return [
            {
                "prompt": "帮我搜索 {keyword} 相关的商品。",
                "placeholders": ["keyword"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "search_products", "arg_template": {"keyword": "{keyword}"}}],
                "answer_template": "搜索结果：{observation}",
                "group_id_template": "search_{keyword}",
            },
            {
                "prompt": "Search for products related to {keyword}.",
                "placeholders": ["keyword"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "search_products", "arg_template": {"keyword": "{keyword}"}}],
                "answer_template": "Search results: {observation}",
                "group_id_template": "search_{keyword}",
            },
            {
                "prompt": "帮我看看 {category} 类别有哪些商品。",
                "placeholders": ["category"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "search_products", "arg_template": {"category": "{category}"}}],
                "answer_template": "{category} 类别商品：{observation}",
                "group_id_template": "cat_{category}",
            },
            {
                "prompt": "Show me all products in the {category} category.",
                "placeholders": ["category"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "search_products", "arg_template": {"category": "{category}"}}],
                "answer_template": "Products in {category}: {observation}",
                "group_id_template": "cat_{category}",
            },
            {
                "prompt": "帮我看看商品 {product_id} 的详细信息。",
                "placeholders": ["product_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_product_details", "arg_template": {"product_id": "{product_id}"}}],
                "answer_template": "商品详情：{observation}",
                "group_id_template": "product_entity_{product_id}",
            },
            {
                "prompt": "Get details for product {product_id}.",
                "placeholders": ["product_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_product_details", "arg_template": {"product_id": "{product_id}"}}],
                "answer_template": "Product details: {observation}",
                "group_id_template": "product_entity_{product_id}",
            },
            {
                "prompt": "商品 {product_id} 还有库存吗？",
                "placeholders": ["product_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "check_stock", "arg_template": {"product_id": "{product_id}"}}],
                "answer_template": "库存查询结果：{observation}",
                "group_id_template": "product_entity_{product_id}",
            },
            {
                "prompt": "Is product {product_id} in stock?",
                "placeholders": ["product_id"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "check_stock", "arg_template": {"product_id": "{product_id}"}}],
                "answer_template": "Stock check result: {observation}",
                "group_id_template": "product_entity_{product_id}",
            },
        ]

    def generate_entities(self) -> dict:
        p = random.choice(self._db)
        return {
            "product_id": p["product_id"],
            "keyword": random.choice(["earbuds", "keyboard", "shoes", "book", "chair", "lamp", "coffee", "yoga"]),
            "category": random.choice(CATEGORIES),
        }


if __name__ == "__main__":
    env = InventoryEnv()
    for i, t in enumerate(env.get_user_templates()[:3]):
        s = env.generate_sample(t, env.generate_entities(), f"test_inv_{i:03d}")
        print(json.dumps(s, indent=2, ensure_ascii=False))
        print("---")
