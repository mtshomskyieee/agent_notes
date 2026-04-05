"""Run: uv run python -m agent_patterns"""

from __future__ import annotations

from agent_patterns import __version__
from agent_patterns.persona import PERSONAS


def main() -> None:
    print(f"agent_patterns {__version__}")
    print("Patterns (see pipeline.md):")
    for name in (
        "thin_shell",
        "confidence_route",
        "streaming_agent",
        "persona",
        "memory",
        "clarify",
        "degradation",
    ):
        print(f"  - {name}")
    print(f"Personas: {', '.join(sorted(PERSONAS))}")


if __name__ == "__main__":
    main()
