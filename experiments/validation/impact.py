"""Which recorded steps does a commit range affect?

`changes(repo, old, new)` lists the changed paths with their old-file line
ranges; `affected(record, changes, old_sources)` decides for one step record.
Every uncertain case resolves to "affected" (the step runs again).

Line attribution (old file, ast): a changed line inside a function BODY belongs
to that function (innermost def); a line in a def header (decorators,
signature, defaults) belongs to the enclosing scope, which evaluates it; the
def line of a one-line function belongs to both. Lambdas and comprehensions
are not boundaries (attributed to their enclosing function: conservative).
Module level and class bodies make the file's import itself the dependency.
Insertions are anchored to the old lines on both sides.
"""
from __future__ import annotations

import ast
import re
import subprocess

from experiments.validation import policy

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r


def commit_exists(repo, sha):
    return git(repo, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode == 0


def changes(repo, old, new):
    """[(status, old_path, new_path, old_lines (set of ints) or None for 'all')]."""
    out = []
    ns = git(repo, "diff", "--no-renames", "--name-status", old, new).stdout.splitlines()
    for line in ns:
        parts = line.split("\t")
        st, path = parts[0][0], parts[-1]
        if st == "M":
            lines = set()
            diff = git(repo, "diff", "--no-renames", "-U0", old, new, "--", path).stdout
            if "Binary files" in diff:
                lines = None
            for h in diff.splitlines():
                m = _HUNK.match(h)
                if not m:
                    continue
                a, b = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
                if b == 0:
                    lines.update({max(a, 1), a + 1})
                else:
                    lines.update(range(a, a + b))
            out.append(("M", path, path, lines))
        elif st == "A":
            out.append(("A", None, path, None))
        else:                       # D, T (type change), anything else: the whole file
            out.append((st, path, None if st == "D" else path, None))
    return out


def scopes(source, lines):
    """For changed old lines: (module_level: bool, functions: set of firstlineno)."""
    tree = ast.parse(source)
    funcs = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first = min([d.lineno for d in node.decorator_list] + [node.lineno])
            body = node.body[0].lineno
            funcs.append((first, node.lineno, body, node.end_lineno))
    module, hit = False, set()
    for L in lines:
        holding = sorted((f for f in funcs if f[2] <= L <= f[3]), key=lambda f: f[0])
        if not holding:                  # module level, class body or a top-level def header
            module = True
            continue
        inner = holding[-1]
        hit.add(inner[0])
        if L == inner[1]:                # one-line def: its header belongs outside too
            if len(holding) > 1:
                hit.add(holding[-2][0])
            else:
                module = True
    return module, hit


def kernel_hit(chs, old_sources):
    """Changed kernel lines in the range: list of reasons (empty = none)."""
    reasons = []
    for st, op, np_, lines in chs:
        for p in {op, np_} - {None}:
            if policy.is_kernel_file(p):
                reasons.append(f"kernel file {p} ({st})")
            if policy.is_full_file(p):
                reasons.append(f"full-validation file {p} ({st})")
        names = policy.KERNEL_FUNCTIONS.get(op or "")
        if names:
            if st != "M" or lines is None:
                reasons.append(f"kernel functions of {op} ({st})")
                continue
            src = old_sources(op)
            try:
                tree = ast.parse(src)
            except (SyntaxError, TypeError):
                reasons.append(f"{op} does not parse")
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
                    first = min([d.lineno for d in node.decorator_list] + [node.lineno])
                    if any(first <= L <= node.end_lineno for L in lines):
                        reasons.append(f"kernel function {op}:{node.name}")
    return sorted(set(reasons))


def affected(rec, chs, old_sources):
    """Reasons why the range affects this step record (empty list = unaffected).

    rec: the merged trace of the step, repository paths relative:
      executed {path: [firstlineno, ...]}, loaded [path], reads_repo [path],
      listings_repo [dir], flags [..]."""
    if not chs:
        return []
    reasons = []
    flags = set(rec.get("flags", ()))
    if "git" in flags:
        return ["the step ran git (its outcome may depend on the tree): any change reruns it"]
    executed = {p: set(v) for p, v in rec.get("executed", {}).items()}
    loaded = set(rec.get("loaded", ()))
    reads = set(rec.get("reads_repo", ()))
    listings = set(rec.get("listings_repo", ()))
    for st, op, np_, lines in chs:
        for p in (op, np_):
            if p is None:
                continue
            parent = p.rsplit("/", 1)[0] if "/" in p else ""
            if st in ("A", "D") and parent in listings:
                reasons.append(f"{p} {st} in a directory the step listed")
            if "shell" in flags and (p.endswith(".sh") or p.startswith(("bin/", "slurm/"))):
                reasons.append(f"{p} changed and the step ran a shell")
        if op is None:
            continue
        if op in reads:
            reasons.append(f"{op} ({st}) was read by the step")
        if op not in loaded and op not in executed:
            continue
        if st != "M" or lines is None:
            reasons.append(f"{op} ({st}) was loaded by the step")
            continue
        if not op.endswith(".py"):
            reasons.append(f"{op} changed")
            continue
        try:
            module, funcs = scopes(old_sources(op), lines)
        except (SyntaxError, ValueError, TypeError):
            reasons.append(f"{op}: old source does not parse")
            continue
        if module:
            reasons.append(f"{op}: module/class-level change in a loaded file")
        ran = funcs & executed.get(op, set())
        if ran:
            reasons.append(f"{op}: executed function(s) at line(s) {sorted(ran)} changed")
    return sorted(set(reasons))
