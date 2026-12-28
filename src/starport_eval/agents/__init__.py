"""Pluggable coding agent harnesses for Starport evaluation."""

from starport_eval.agents.base import AgentAdapter, AgentConfig, run_agent_suite
from starport_eval.agents.builtin import BuiltinReActAdapter
from starport_eval.agents.dsh_agent import DshAgentAdapter
from starport_eval.agents.pi_agent import PiAgentAdapter

ADAPTERS: dict[str, type[AgentAdapter]] = {
    "builtin": BuiltinReActAdapter,
    "pi": PiAgentAdapter,
    "dsh": DshAgentAdapter,
}

__all__ = [
    "ADAPTERS",
    "AgentAdapter",
    "AgentConfig",
    "BuiltinReActAdapter",
    "DshAgentAdapter",
    "PiAgentAdapter",
    "run_agent_suite",
]
