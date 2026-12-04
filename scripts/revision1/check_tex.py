"""Structural sanity check for a LaTeX manuscript when no TeX compiler is available.

Usage: py -3.11 scripts/revision1/check_tex.py paper/Part1_reviewed.tex
Checks: environment balance, brace balance (outside comments and verbatim-free text),
undefined \\ref / \\cite targets, unused labels/bibitems, missing image files,
control characters, and leftover PLACEHOLDER markers.
"""
import io
import re
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1]).resolve()
raw = io.open(path, encoding="utf8").read()
lines = raw.split("\n")
problems = []

# strip comments (unescaped %)
body = "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in lines)
start = body.find(r"\begin{document}")
doc = body[start:]

for i, l in enumerate(lines, 1):
    if any(c in l for c in "\t\x07\x08\x0b\x0c\r"):
        problems.append(f"control character on line {i}")

begins = Counter(re.findall(r"\\begin\{([^}]+)\}", doc))
ends = Counter(re.findall(r"\\end\{([^}]+)\}", doc))
for env in set(begins) | set(ends):
    if begins[env] != ends[env]:
        problems.append(f"environment {env}: {begins[env]} begin vs {ends[env]} end")

depth = 0
for i, l in enumerate(doc.split("\n")):
    clean = re.sub(r"\\[{}]", "", l)
    depth += clean.count("{") - clean.count("}")
    if depth < 0:
        problems.append(f"brace depth negative near document line {i}")
        depth = 0
if depth != 0:
    problems.append(f"unbalanced braces at end of document: depth {depth}")

labels = re.findall(r"\\label\{([^}]+)\}", doc)
dup = [k for k, v in Counter(labels).items() if v > 1]
if dup:
    problems.append(f"duplicate labels: {dup}")
refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", doc))
for r in sorted(refs - set(labels)):
    problems.append(f"undefined \\ref: {r}")

bibs = re.findall(r"\\bibitem\{([^}]+)\}", doc)
cites = set()
for grp in re.findall(r"\\cite\{([^}]+)\}", doc):
    cites.update(k.strip() for k in grp.split(","))
for c in sorted(cites - set(bibs)):
    problems.append(f"undefined \\cite: {c}")
for b in sorted(set(bibs) - cites):
    problems.append(f"bibitem never cited: {b}")
m = re.search(r"\\begin\{thebibliography\}\{(\d+)\}", doc)
if m and int(m.group(1)) < len(bibs):
    problems.append(f"thebibliography width {m.group(1)} < {len(bibs)} items")

gp = re.search(r"\\graphicspath\{(.*)\}", body)
search = [path.parent] + ([path.parent / d for d in re.findall(r"\{([^{}]+)\}", gp.group(1))] if gp else [])
# Upload layout: graphs/revision1/ is uploaded next to the .tex and renamed to Figures/.
FIG_ROOT = Path(__file__).resolve().parents[2] / "graphs" / "revision1"
for img in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", doc):
    mapped = FIG_ROOT / img[len("Figures/"):] if img.startswith("Figures/") else None
    if not (any((d / img).exists() for d in search) or (mapped is not None and mapped.exists())):
        problems.append(f"missing image: {img}")

placeholders = [i for i, l in enumerate(lines, 1) if "PLACEHOLDER" in l]
leftover_cite = re.findall(r"\[cite:[^\]]*\]", doc)
if leftover_cite:
    problems.append(f"stray [cite: ...] artifacts: {len(leftover_cite)}")
hard_refs = re.findall(r"(?:Fig\.|Figure|Table)\s*~?\s*\d+\b", doc)
if hard_refs:
    problems.append(f"hard-coded figure/table numbers: {hard_refs}")

print(f"{path.name}: {len(labels)} labels, {len(refs)} refs, {len(bibs)} bibitems, {len(cites)} cited keys")
print(f"PLACEHOLDER markers on lines: {placeholders}")
print("\n".join(problems) if problems else "NO STRUCTURAL PROBLEMS FOUND")
sys.exit(1 if problems else 0)
