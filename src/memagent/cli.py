"""Tiny interactive demo: python -m memagent.cli

Type statements to store them, questions ending in '?' to search,
':profile', ':history <predicate>', ':consolidate' or ':quit'.
"""

from __future__ import annotations

import sys

from .memory import Memory, answer_from


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    mem = Memory(path=argv[0] if argv else ":memory:")
    user = "demo"
    print("memagent demo. Statements are stored; questions end with '?'.")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == ":quit":
            break
        if line == ":profile":
            print(mem.profile(user))
        elif line.startswith(":history "):
            for m in mem.history(line.split()[1], user):
                print(("  " if m.active else "  (old) ") + m.text)
        elif line == ":consolidate":
            print(mem.consolidate(user, min_age_days=0))
        elif line.endswith("?"):
            hits = mem.search(line, user, k=3)
            print("->", answer_from(hits, line) or "(no fact found)")
            for h in hits:
                print(f"   {h.score:.2f}  {h.item.text}")
        else:
            r = mem.add(line, user)
            for m in r.added:
                print("   + " + m.text)
            for m in r.superseded:
                print("   - " + m.text + " (superseded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
