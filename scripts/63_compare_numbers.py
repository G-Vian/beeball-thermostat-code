import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", re.M)


def load(path):
    return dict(PATTERN.findall(Path(path).read_text(encoding="utf-8")))


def main(argv):
    if not argv:
        print("usage: python scripts/63_compare_numbers.py REF [NEW] [TEX ...]")
        return 2
    ref = load(argv[0])
    new = load(argv[1] if len(argv) > 1 else ROOT / "tex" / "numbers.tex")
    used = set()
    for f in argv[2:]:
        used |= set(re.findall(r"\\([A-Za-z]+)", Path(f).read_text(encoding="utf-8")))
    names = sorted(set(ref) | set(new))
    diff = [(k, ref.get(k, "(missing)"), new.get(k, "(missing)")) for k in names if ref.get(k) != new.get(k)]
    n_used = sum(k in used for k, _, _ in diff)
    print(f"{len(diff)} of {len(names)} macros differ" + (f"; used in the LaTeX files: {n_used}" if used else ""))
    for k, a, b in diff:
        print(("USED  " if k in used else "      ") + f"{k}: {a} -> {b}")
    return int(n_used > 0 if used else len(diff) > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
