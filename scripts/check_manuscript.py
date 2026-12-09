from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
article = (root / "article.tex").read_text(encoding="utf-8")
refs = (root / "references.tex").read_text(encoding="utf-8")

expected_headings = [
    "Введение",
    "Анализ работ",
    "Постановка задачи",
    "Решение",
    "Экспериментальная проверка",
    "Заключение",
]
section_paths = re.findall(r"\\input\{(sections/[^}]+)\}", article)
assert len(section_paths) == len(expected_headings), "Section count mismatch"
text = article + "\n" + "\n".join(
    (root / f"{path}.tex").read_text(encoding="utf-8") for path in section_paths
)
assert re.findall(r"\\section\{([^}]+)\}", text) == expected_headings
assert r"\documentclass{misisarticle}" in article
assert r"\input{references.tex}" in article
assert r"\printbibliography" not in article

keys_in_text = [
    key.strip()
    for group in re.findall(r"\\cite(?:\[[^]]*\])*\{([^}]+)\}", text)
    for key in group.split(",")
]
items = re.findall(r"\\bibitem\{([^}]+)\}", refs)
assert items == list(dict.fromkeys(keys_in_text)), "Bibliography order or coverage mismatch"
assert len(items) >= 8
for label in re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", text):
    assert rf"\ref{{{label}}}" in text, f"Missing cross-reference for {label}"

print(f"PASS: {len(section_paths)} sections, {len(items)} bibliography items, tables and figures referenced")
