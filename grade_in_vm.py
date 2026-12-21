"""Run ONLY inside a fresh offline, unprivileged, disposable guest with no secrets or host mounts."""
import ast
import json
import re
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Grading requires Python assertions")
_, tasks, index, response = sys.argv
item = json.loads(Path(tasks).read_text())[int(index)]
choice = json.loads(Path(response).read_text())["choices"][0]
if choice["finish_reason"] != "stop":
    raise SystemExit("Model did not finish normally")
source = choice["message"]["content"].strip()
match = re.fullmatch(r"```(?:python|py)?[ \t]*\n([\s\S]*?)\n```",source,re.I)
tree = ast.parse(match.group(1) if match else source)
name = item["signature"].split("(")[0].split()[1]
assert any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body)
scope = {}
exec(compile(tree, "submission.py", "exec"), scope)
exec(compile(item["tests"], "checks.py","exec"), {name:scope[name]})
print("MARTYN_CHECKS_FINISHED")
