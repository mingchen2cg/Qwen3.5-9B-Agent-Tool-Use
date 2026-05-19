"""Synthetic tool environments for generating agent training data."""

from .base_env import BaseSyntheticEnv
from .order_env import OrderEnv
from .calendar_env import CalendarEnv
from .inventory_env import InventoryEnv
from .calculator_env import CalculatorEnv
from .sql_env import SqlEnv
from .mixed_env import MixedEnv
from .error_env import ErrorEnv

ALL_ENVS = {
    "order": OrderEnv,
    "calendar": CalendarEnv,
    "inventory": InventoryEnv,
    "calculator": CalculatorEnv,
    "sql": SqlEnv,
    "mixed": MixedEnv,
    "error": ErrorEnv,
}

__all__ = [
    "BaseSyntheticEnv",
    "OrderEnv",
    "CalendarEnv",
    "InventoryEnv",
    "CalculatorEnv",
    "SqlEnv",
    "MixedEnv",
    "ErrorEnv",
    "ALL_ENVS",
]
