"""Error recovery synthetic environment.

Generates samples where tools fail, return errors, or require missing arguments.
Trains the model to handle failures gracefully.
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

# Simulated failure modes
ERROR_RESPONSES = {
    "not_found": {"error": "Resource not found", "code": 404},
    "timeout": {"error": "Request timed out after 30 seconds", "code": 504},
    "permission": {"error": "Permission denied: insufficient privileges", "code": 403},
    "rate_limit": {"error": "Rate limit exceeded. Try again in 60 seconds", "code": 429},
    "invalid_input": {"error": "Invalid input: parameter validation failed", "code": 400},
}


class ErrorEnv(BaseSyntheticEnv):
    env_type = "error"

    def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": "get_order_status",
                "description": "Get the current status of an order.",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
            },
            {
                "name": "search_products",
                "description": "Search products by keyword.",
                "parameters": {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]},
            },
            {
                "name": "get_weather",
                "description": "Get current weather for a location.",
                "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]},
            },
            {
                "name": "send_email",
                "description": "Send an email.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                    },
                    "required": ["to", "subject", "body"],
                },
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
                    },
                    "required": ["title", "start_time", "end_time"],
                },
            },
        ]

    def get_executor(self) -> dict[str, Callable]:
        return {
            "get_order_status": self._exec_order_error,
            "search_products": self._exec_search_error,
            "get_weather": self._exec_weather_error,
            "send_email": self._exec_email_error,
            "create_event": self._exec_event_error,
        }

    def _exec_order_error(self, order_id: str) -> dict:
        if order_id.startswith("OD-999"):
            return ERROR_RESPONSES["not_found"]
        return ERROR_RESPONSES["timeout"]

    def _exec_search_error(self, keyword: str) -> dict:
        if keyword.lower() == "restricted":
            return ERROR_RESPONSES["permission"]
        return ERROR_RESPONSES["rate_limit"]

    def _exec_weather_error(self, location: str) -> dict:
        return ERROR_RESPONSES["timeout"]

    def _exec_email_error(self, to: str, subject: str, body: str) -> dict:
        if "@" not in to:
            return ERROR_RESPONSES["invalid_input"]
        return ERROR_RESPONSES["permission"]

    def _exec_event_error(self, title: str, start_time: str, end_time: str) -> dict:
        return ERROR_RESPONSES["rate_limit"]

    def get_user_templates(self) -> list[dict]:
        return [
            # Tool returns 404
            {
                "prompt": "帮我查一下订单 OD-999999 的状态。",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [{"name": "get_order_status", "arg_template": {"order_id": "OD-999999"}}],
                "answer_template": "很抱歉，查询订单时遇到问题：{observation}。请检查订单号是否正确。",
                "group_id_template": "error_order_notfound",
            },
            {
                "prompt": "Look up order OD-999001 status.",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [{"name": "get_order_status", "arg_template": {"order_id": "OD-999001"}}],
                "answer_template": "I encountered an issue looking up the order: {observation}. Please verify the order ID.",
                "group_id_template": "error_order_notfound_en",
            },
            # Tool times out
            {
                "prompt": "帮我查一下今天北京的天气。",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [{"name": "get_weather", "arg_template": {"location": "Beijing"}}],
                "answer_template": "很抱歉，天气查询服务暂时不可用：{observation}。请稍后再试。",
                "group_id_template": "error_weather_timeout",
            },
            {
                "prompt": "What's the weather like in Shanghai today?",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [{"name": "get_weather", "arg_template": {"location": "Shanghai"}}],
                "answer_template": "Sorry, the weather service is currently unavailable: {observation}. Please try again later.",
                "group_id_template": "error_weather_timeout_en",
            },
            # Tool returns permission error
            {
                "prompt": "帮我搜索 restricted 相关的商品。",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [{"name": "search_products", "arg_template": {"keyword": "restricted"}}],
                "answer_template": "搜索时遇到权限问题：{observation}。您可能需要更高权限才能执行此搜索。",
                "group_id_template": "error_search_permission",
            },
            # Tool returns rate limit
            {
                "prompt": "Search for laptops.",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [{"name": "search_products", "arg_template": {"keyword": "laptops"}}],
                "answer_template": "I hit a rate limit while searching: {observation}. Please wait a moment and try again.",
                "group_id_template": "error_search_ratelimit",
            },
            # Invalid email address
            {
                "prompt": "帮我发一封邮件给 test，主题是 Hello，内容是 Hi there。",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [{"name": "send_email", "arg_template": {"to": "test", "subject": "Hello", "body": "Hi there"}}],
                "answer_template": "发送邮件时出错：{observation}。请检查收件人邮箱地址是否正确。",
                "group_id_template": "error_email_invalid",
            },
            # Missing required argument scenario
            {
                "prompt": "帮我创建一个日程。",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [],
                "answer_template": "创建日程需要提供以下信息：标题（title）、开始时间（start_time）和结束时间（end_time）。请补充这些信息后我再帮您创建。",
                "group_id_template": "error_missing_args",
            },
            {
                "prompt": "Create a calendar event for me.",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [],
                "answer_template": "To create a calendar event, I need the following information: title, start_time, and end_time. Please provide these details.",
                "group_id_template": "error_missing_args_en",
            },
            # Tool not available scenario
            {
                "prompt": "帮我预测明天北京的气温。",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [],
                "answer_template": "抱歉，我目前没有天气预测工具可以使用。我可以提供一般性的天气信息查询，但无法进行精确预测。建议您查看专业天气预报网站获取准确信息。",
                "group_id_template": "error_tool_unavailable",
            },
            {
                "prompt": "Predict tomorrow's temperature in Beijing.",
                "placeholders": [],
                "task_type": "error_recovery",
                "tool_calls": [],
                "answer_template": "I'm sorry, but I don't have access to a weather prediction tool. I recommend checking a professional weather forecast website for accurate predictions.",
                "group_id_template": "error_tool_unavailable_en",
            },
        ]

    def generate_sample(self, template: dict, entities: dict, sample_id: str, split: str = "train") -> dict:
        """Override to handle error scenarios where no tool call may be made."""
        prompt = template["prompt"]
        tools = self.get_tool_schemas()
        messages = [build_system_message(), build_user_message(prompt)]

        tool_calls_spec = template.get("tool_calls", [])

        if not tool_calls_spec:
            # No tool call scenario (missing args or tool unavailable)
            final_answer = template.get("answer_template", "I cannot perform this action.")
            messages.append(build_assistant_message(final_answer))
        else:
            # Tool call that results in error
            tc = tool_calls_spec[0]
            args = {}
            for k, v in tc["arg_template"].items():
                args[k] = v

            messages.append(build_tool_call_message(tc["name"], args))
            observation = self.execute_tool(tc["name"], args)
            messages.append(build_tool_response_message(tc["name"], observation))

            final_answer = template.get("answer_template", "Error: {observation}")
            final_answer = final_answer.replace("{observation}", observation)
            messages.append(build_assistant_message(final_answer))

        group_id = template.get("group_id_template", sample_id).format(**entities, sample_id=sample_id)
        return {
            "id": sample_id,
            "source": "synthetic",
            "messages": messages,
            "tools": tools,
            "metadata": {
                "task_type": template.get("task_type", "error_recovery"),
                "split": split,
                "group_id": group_id,
                "env_type": self.env_type,
            },
        }

    def generate_entities(self) -> dict:
        return {}


if __name__ == "__main__":
    env = ErrorEnv()
    for i, t in enumerate(env.get_user_templates()[:3]):
        s = env.generate_sample(t, env.generate_entities(), f"test_err_{i:03d}")
        print(json.dumps(s, indent=2, ensure_ascii=False))
        print("---")
