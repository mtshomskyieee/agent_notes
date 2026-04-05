"""CLI: uv run python -m math_tutor 'integrate x**2 from 0 to 1'"""

from __future__ import annotations

import argparse
import asyncio
import sys

from math_tutor.service import MathTutor


async def _run(args: argparse.Namespace) -> int:
    tutor = MathTutor(args.user)
    if args.stream:
        async for chunk in tutor.stream_answer(args.question):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        sys.stdout.write("\n")
    else:
        reply = await tutor.answer(args.question)
        print(reply.text)
        if args.verbose:
            print(
                f"[agent={reply.used_agent} tool_direct={reply.used_tool_direct} "
                f"clarified={reply.clarified}]",
                file=sys.stderr,
            )
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="Math tutor demo (pipeline patterns)")
    p.add_argument("question", nargs="?", default="What is sqrt(144) + 2?")
    p.add_argument("--user", default="cli", help="Stable user id for session memory")
    p.add_argument("--stream", action="store_true", help="Stream agent/tool status + tokens")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
