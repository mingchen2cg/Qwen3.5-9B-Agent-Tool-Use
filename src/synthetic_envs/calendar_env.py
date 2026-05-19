"""Calendar / event management synthetic environment."""

import json
import random
from datetime import datetime, timedelta
from typing import Callable

from .base_env import (
    BaseSyntheticEnv,
    build_assistant_message,
    build_system_message,
    build_tool_call_message,
    build_tool_response_message,
    build_user_message,
    generate_id,
    random_datetime,
)


EVENT_TITLES = [
    "Team Standup", "Project Review", "Client Meeting", "Lunch with Partner",
    "Code Review Session", "Sprint Planning", "One-on-One", "Workshop",
    "Interview", "Demo Day", "Tech Talk", "Brainstorming", "Budget Review",
    "All Hands", "Design Review", "QA Sync", "Onboarding Session",
]

LOCATIONS = [
    "Conference Room A", "Conference Room B", "Room 301", "Room 502",
    "Online (Zoom)", "Online (Teams)", "Cafe", "Main Hall",
]

ATTENDEES_POOL = [
    "Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry",
    "Ivy", "Jack", "Kate", "Leo", "Mia", "Noah", "Olivia", "Peter",
]


def _random_event(event_num: int) -> dict:
    event_id = f"EVT-{event_num:06d}"
    title = random.choice(EVENT_TITLES)
    base_date = datetime(2026, 1, 1) + timedelta(days=random.randint(0, 180))
    hour = random.randint(9, 17)
    start = base_date.replace(hour=hour, minute=0, second=0)
    duration = random.choice([30, 60, 90, 120])
    end = start + timedelta(minutes=duration)
    num_attendees = random.randint(1, 5)
    attendees = random.sample(ATTENDEES_POOL, num_attendees)
    return {
        "event_id": event_id,
        "title": title,
        "start_time": start.strftime("%Y-%m-%d %H:%M"),
        "end_time": end.strftime("%Y-%m-%d %H:%M"),
        "location": random.choice(LOCATIONS),
        "attendees": attendees,
    }


class CalendarEnv(BaseSyntheticEnv):
    env_type = "calendar"

    def __init__(self):
        self._db: dict[str, dict] = {}
        for i in range(1, 301):
            ev = _random_event(i)
            self._db[ev["event_id"]] = ev

    def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": "create_event",
                "description": "Create a new calendar event.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "start_time": {"type": "string", "description": "Format: YYYY-MM-DD HH:MM"},
                        "end_time": {"type": "string", "description": "Format: YYYY-MM-DD HH:MM"},
                        "location": {"type": "string"},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["title", "start_time", "end_time"],
                },
            },
            {
                "name": "get_events",
                "description": "Get all events on a given date.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {"type": "string", "description": "Format: YYYY-MM-DD"}
                    },
                    "required": ["date"],
                },
            },
            {
                "name": "check_conflict",
                "description": "Check if a proposed time slot conflicts with existing events.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_time": {"type": "string"},
                        "end_time": {"type": "string"},
                    },
                    "required": ["start_time", "end_time"],
                },
            },
            {
                "name": "delete_event",
                "description": "Delete a calendar event by ID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "event_id": {"type": "string"}
                    },
                    "required": ["event_id"],
                },
            },
        ]

    def get_executor(self) -> dict[str, Callable]:
        return {
            "create_event": self._exec_create,
            "get_events": self._exec_get_events,
            "check_conflict": self._exec_check_conflict,
            "delete_event": self._exec_delete,
        }

    def _exec_create(self, title: str, start_time: str, end_time: str, location: str = "", attendees: list = None) -> dict:
        eid = f"EVT-{len(self._db) + 1:06d}"
        ev = {"event_id": eid, "title": title, "start_time": start_time, "end_time": end_time, "location": location or "TBD", "attendees": attendees or []}
        self._db[eid] = ev
        return {"status": "created", "event": ev}

    def _exec_get_events(self, date: str) -> dict:
        events = [e for e in self._db.values() if e["start_time"].startswith(date)]
        return {"date": date, "events": events, "count": len(events)}

    def _exec_check_conflict(self, start_time: str, end_time: str) -> dict:
        start = datetime.strptime(start_time, "%Y-%m-%d %H:%M")
        end = datetime.strptime(end_time, "%Y-%m-%d %H:%M")
        conflicts = []
        for e in self._db.values():
            es = datetime.strptime(e["start_time"], "%Y-%m-%d %H:%M")
            ee = datetime.strptime(e["end_time"], "%Y-%m-%d %H:%M")
            if start < ee and end > es:
                conflicts.append(e)
        return {"has_conflict": len(conflicts) > 0, "conflicting_events": conflicts}

    def _exec_delete(self, event_id: str) -> dict:
        if event_id in self._db:
            del self._db[event_id]
            return {"status": "deleted", "event_id": event_id}
        return {"error": f"Event {event_id} not found"}

    def get_user_templates(self) -> list[dict]:
        return [
            {
                "prompt": "帮我看看 {date} 有哪些日程安排。",
                "placeholders": ["date"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_events", "arg_template": {"date": "{date}"}}],
                "answer_template": "{date} 的日程安排：{observation}",
                "group_id_template": "date_entity_{date}",
            },
            {
                "prompt": "What events do I have on {date}?",
                "placeholders": ["date"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_events", "arg_template": {"date": "{date}"}}],
                "answer_template": "Events on {date}: {observation}",
                "group_id_template": "date_entity_{date}",
            },
            {
                "prompt": "我想创建一个日程：{title}，时间是 {start_time} 到 {end_time}。",
                "placeholders": ["title", "start_time", "end_time"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "create_event", "arg_template": {"title": "{title}", "start_time": "{start_time}", "end_time": "{end_time}"}}],
                "answer_template": "日程已创建：{observation}",
                "group_id_template": "create_{start_time}",
            },
            {
                "prompt": "Schedule a meeting: {title} from {start_time} to {end_time}.",
                "placeholders": ["title", "start_time", "end_time"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "create_event", "arg_template": {"title": "{title}", "start_time": "{start_time}", "end_time": "{end_time}"}}],
                "answer_template": "Meeting scheduled: {observation}",
                "group_id_template": "create_{start_time}",
            },
            {
                "prompt": "检查一下 {start_time} 到 {end_time} 这段时间有没有冲突。",
                "placeholders": ["start_time", "end_time"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "check_conflict", "arg_template": {"start_time": "{start_time}", "end_time": "{end_time}"}}],
                "answer_template": "冲突检查结果：{observation}",
                "group_id_template": "conflict_{start_time}",
            },
            {
                "prompt": "Is there any conflict between {start_time} and {end_time}?",
                "placeholders": ["start_time", "end_time"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "check_conflict", "arg_template": {"start_time": "{start_time}", "end_time": "{end_time}"}}],
                "answer_template": "Conflict check result: {observation}",
                "group_id_template": "conflict_{start_time}",
            },
            {
                "prompt": "帮我看看 {date} 下午有没有空。",
                "placeholders": ["date"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_events", "arg_template": {"date": "{date}"}}],
                "answer_template": "{date} 下午的日程：{observation}",
                "group_id_template": "date_entity_{date}",
            },
            {
                "prompt": "Am I free on the afternoon of {date}?",
                "placeholders": ["date"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_events", "arg_template": {"date": "{date}"}}],
                "answer_template": "Afternoon schedule on {date}: {observation}",
                "group_id_template": "date_entity_{date}",
            },
            {
                "prompt": "帮我查一下 {date} 上午有没有会议。",
                "placeholders": ["date"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_events", "arg_template": {"date": "{date}"}}],
                "answer_template": "{date} 上午的会议：{observation}",
                "group_id_template": "date_entity_{date}",
            },
            {
                "prompt": "Check if I have any meetings on {date} morning.",
                "placeholders": ["date"],
                "task_type": "single_tool",
                "tool_calls": [{"name": "get_events", "arg_template": {"date": "{date}"}}],
                "answer_template": "Morning meetings on {date}: {observation}",
                "group_id_template": "date_entity_{date}",
            },
        ]

    def generate_entities(self) -> dict:
        ev = random.choice(list(self._db.values()))
        st = datetime.strptime(ev["start_time"], "%Y-%m-%d %H:%M")
        new_start = st + timedelta(days=random.randint(1, 30))
        new_end = new_start + timedelta(minutes=random.choice([30, 60, 90]))
        return {
            "event_id": ev["event_id"],
            "date": ev["start_time"][:10],
            "title": random.choice(EVENT_TITLES),
            "start_time": new_start.strftime("%Y-%m-%d %H:%M"),
            "end_time": new_end.strftime("%Y-%m-%d %H:%M"),
        }


if __name__ == "__main__":
    env = CalendarEnv()
    for i, t in enumerate(env.get_user_templates()[:3]):
        s = env.generate_sample(t, env.generate_entities(), f"test_cal_{i:03d}")
        print(json.dumps(s, indent=2, ensure_ascii=False))
        print("---")
