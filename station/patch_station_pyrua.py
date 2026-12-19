"""Station patch (run ON the laptop with its Python, only with the user's OK): PyRUA on the station page.

    ssh dzkchen "<python.exe> -u -" < station/patch_station_pyrua.py

- monitor.html: Policy menu gets "PyRUA · Claude" (tag "[pyrua:<model>:both:<effort>] <id> <task>", answered by the
  adapter bridge); PyRUA runs may last up to 1800 s (default 1800), the other Claude policies keep 600 s; the program
  view names PyRUA's current cell file.
- monitor.py: run duration cap 1800 s for "[pyrua" tasks, 600 s for everything else (user, 2026-12-04: 30 min runs).
Backups go to C:\\robot\\real\\.deploy_backup\\<time>_pyrua\\. Each edit must match exactly once or nothing is written.
The station must be restarted to load monitor.py (the page reloads monitor.html itself).
"""

import shutil
import time
from pathlib import Path

REAL = Path(r"C:\robot\real")
html_p, py_p = REAL / "monitor.html", REAL / "monitor.py"
html = open(html_p, encoding="utf-8", newline="").read()     # keep the files' own line endings
py = open(py_p, encoding="utf-8", newline="").read()
EOL_H = "\r\n" if "\r\n" in html else "\n"
EOL_P = "\r\n" if "\r\n" in py else "\n"

capx_line = next(l for l in html.splitlines() if '<option value="capx">' in l)
pyrua_line = capx_line.replace('value="capx"', 'value="pyrua"').replace("CaP-X", "PyRUA")
HTML_EDITS = [
    (capx_line + EOL_H, capx_line + EOL_H + pyrua_line + EOL_H),
    ('id="dur" value="60" min="5" max="600"', 'id="dur" value="60" min="5" max="1800"'),
    ('if (ext && +$("#dur").value < 240) $("#dur").value = 600;',
     'if (ext && +$("#dur").value < 240) $("#dur").value = policy() === "pyrua" ? 1800 : 600;' + EOL_H +
     '        if (ext && policy() !== "pyrua" && +$("#dur").value > 600) $("#dur").value = 600;'),
    ('duration_s: Math.min(600, Math.max(+$("#dur").value, 240)),',
     'duration_s: Math.min(policy() === "pyrua" ? 1800 : 600, Math.max(+$("#dur").value, 240)),'),
    ('${v.framework === "capx" ? "capx_program.py" : `aspire_program${v.round}.py`}',
     '${v.framework === "capx" ? "capx_program.py" : v.framework === "pyrua" ? '
     '`cells/cell_${String(v.round).padStart(3, "0")}.py` : `aspire_program${v.round}.py`}'),
]
PY_EDITS = [
    ("        duration_s = float(min(max(duration_s or 60, 5), 600))",
     "        cap_s = 1800 if task.startswith(\"[pyrua\") else 600     # PyRUA runs: 30 min (user, 2026-12-04)" + EOL_P +
     "        duration_s = float(min(max(duration_s or 60, 5), cap_s))"),
]


def apply(text, edits, name):
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{name}: expected 1 match, found {n}: {old[:80]!r}; nothing written")
        text = text.replace(old, new)
    return text


new_html, new_py = apply(html, HTML_EDITS, "monitor.html"), apply(py, PY_EDITS, "monitor.py")
backup = REAL / ".deploy_backup" / (time.strftime("%Y%m%d_%H%M%S") + "_pyrua")
backup.mkdir(parents=True)
shutil.copy2(html_p, backup / html_p.name)
shutil.copy2(py_p, backup / py_p.name)
html_p.write_text(new_html, encoding="utf-8", newline="")
py_p.write_text(new_py, encoding="utf-8", newline="")
print(f"patched monitor.html and monitor.py; backups in {backup}; restart the station to load monitor.py")
