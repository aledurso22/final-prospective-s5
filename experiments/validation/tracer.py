"""Per-process execution trace (imported by hook/sitecustomize.py).

Recorded, for files below VALIDATION_REPO:
  executed   every code object that STARTED at least once: (file, qualname,
             co_firstlineno). Python >= 3.12 uses sys.monitoring PY_START and
             returns DISABLE, so each code object costs one callback per
             process; older Pythons fall back to sys.setprofile.
  module code objects ("<module>") mark a file as LOADED.
Audit hook (sys.addaudithook):
  reads      files opened for reading below VALIDATION_REPO or any
             VALIDATION_WATCH root (os.pathsep separated): data caches, the
             dataset, the gate root (inputs written by earlier steps). Python
             source opened by the import system is excluded (covered by
             `executed`); source read as TEXT (inspect, linecache) is recorded
             as a whole-file dependency, except reads for warning/traceback
             display.
  listings   directories listed (os.listdir/os.scandir/glob) below those roots.
  children   subprocesses: a Python child that inherits the trace environment
             records itself; a shell child makes the step depend on every
             tracked shell/slurm file; git beyond read-only queries
             (GIT_READONLY: provenance, launcher guards) makes it depend on the
             whole tree; a
             child launched with an environment WITHOUT the trace variables
             marks the trace incomplete (never reused).
Written at exit to VALIDATION_TRACE_DIR/trace-<pid>.json; a "started" marker is
written first, so a process that never reached its exit handler leaves an
unmatched marker and the trace counts as incomplete.
"""
from __future__ import annotations

import atexit
import json
import os
import sys
import threading

_state = dict(started=False)
EXECUTED: set = set()
READS: set = set()
LISTINGS: set = set()
CHILDREN: list = []
FLAGS: set = set()
_local = threading.local()


def _roots():
    repo = os.path.realpath(os.environ["VALIDATION_REPO"])
    watch = [os.path.realpath(p) for p in os.environ.get("VALIDATION_WATCH", "").split(os.pathsep) if p]
    return repo, watch


def _under(path, roots):
    for r in roots:
        if path == r or path.startswith(r + os.sep):
            return True
    return False


_PYEXE = ("python", "python3")


def _audit(event, args):
    if getattr(_local, "busy", False):
        return
    if event not in ("open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2",
                     "subprocess.Popen", "os.system", "os.posix_spawn", "os.exec", "os.spawn"):
        return
    _local.busy = True
    try:
        _handle(event, args)
    except Exception:
        FLAGS.add("audit_error")
    finally:
        _local.busy = False


def _handle(event, args):
    repo, watch = _ROOTS
    if event == "open":
        path, mode, flags = args
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        path = os.fsdecode(path)
        if mode is not None:
            if any(c in mode for c in "wax+"):
                return
        elif flags is not None and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            return
        full = os.path.realpath(os.path.join(_CWD, path))
        if not _under(full, [repo, *watch]):
            return
        if full.endswith(".pyc") or os.sep + "__pycache__" + os.sep in full:
            return
        if full.endswith(".py"):
            why = _py_read_kind()
            if why != "text":
                return
        READS.add(full)
    elif event in ("os.listdir", "os.scandir"):
        p = args[0] if args else "."
        if p is None:
            p = "."
        if not isinstance(p, (str, bytes, os.PathLike)):
            return
        full = os.path.realpath(os.path.join(_CWD, os.fsdecode(p)))
        # the import system lists sys.path directories to cache their contents;
        # module resolution is covered by `executed` (a new module that changes
        # what an import finds is reached only through a changed import line)
        if _under(full, [repo, *watch]) and _py_read_kind() not in ("import", "pytest"):
            LISTINGS.add(full)
    elif event.startswith("glob.glob"):
        pat = os.fsdecode(args[0])
        base = pat.split("*")[0].split("?")[0].split("[")[0]
        full = os.path.realpath(os.path.join(_CWD, os.path.dirname(base) or "."))
        if _under(full, [repo, *watch]):
            LISTINGS.add(full)
    elif event == "subprocess.Popen":
        exe, argv, cwd, env = args
        if isinstance(argv, (str, bytes)):
            words = os.fsdecode(argv).split()
        else:
            words = [os.fsdecode(a) for a in (argv or [])]
        prog = os.path.basename(os.fsdecode(exe) if exe else (words[0] if words else ""))
        if env is not None:
            keys = {os.fsdecode(k) for k in env}
            if "VALIDATION_TRACE_DIR" not in keys:
                FLAGS.add("untraced_subprocess")
        CHILDREN.append(prog)
        _classify(prog, words)
    else:     # os.system / spawn / exec: a shell or an unknown program
        FLAGS.add("shell")
        CHILDREN.append(event)


#: git queries that only READ the checkout's identity (provenance records, the
#: launcher guards). The gate runs only on a clean checkout at EXPECTED_COMMIT,
#: so their answers differ between commits only by the commit itself.
GIT_READONLY = {"rev-parse", "status", "diff", "log", "show", "ls-files", "describe",
                "cat-file", "rev-list"}


def _git_subcommand(words):
    i = 1
    while i < len(words):
        w = words[i]
        if w in ("-C", "-c", "--git-dir", "--work-tree"):
            i += 2
            continue
        if w.startswith("-"):
            i += 1
            continue
        return w
    return None


def _classify(prog, words=()):
    if prog.startswith(_PYEXE):
        return
    if prog in ("bash", "sh", "zsh", "dash", "env"):
        FLAGS.add("shell")
    elif prog == "git":
        sub = _git_subcommand(list(words))
        FLAGS.add("git-readonly" if sub in GIT_READONLY else "git")
    else:
        FLAGS.add("external:" + prog)


_HELPERS = ("pathlib.py", "pathlib/_local.py", "pathlib/_abc.py", "glob.py", "os.py",
            "shutil.py", "fnmatch.py", "genericpath.py", "posixpath.py")


def _py_read_kind():
    """Who opened / listed: 'import' (the import system, importlib.metadata),
    'pytest' (pytest's own directory walk), 'display' (warning or traceback
    display), else 'text' (the step's own code: inspect, linecache, open)."""
    try:
        f = sys._getframe(3)
    except ValueError:              # opened by the interpreter itself (the main script)
        return "text"
    depth = 0
    kind = "text"
    first = None
    while f is not None and depth < 60:
        fn = f.f_code.co_filename
        if "importlib._bootstrap" in fn or fn.endswith("zipimport.py") \
                or "importlib/metadata" in fn or "importlib_metadata" in fn:
            return "import"
        if first is None and not fn.endswith(_HELPERS):
            first = fn
        if fn.endswith(("warnings.py", "traceback.py", "linecache.py")) and depth < 6 \
                and fn.endswith(("warnings.py", "traceback.py")) or "_pytest/_code/" in fn:
            kind = "display"
        f = f.f_back
        depth += 1
    if kind == "text" and first is not None and "/_pytest/" in first:
        # pytest's directory walk (the gate passes explicit test files; a new
        # conftest.py is a full-validation file in policy.py)
        return "pytest"
    return kind


def _on_start(code, offset):
    fn = code.co_filename
    if fn.startswith(_REPO_PREFIXES):
        EXECUTED.add((fn, getattr(code, "co_qualname", code.co_name), code.co_firstlineno))
    return _DISABLE


def _profile(frame, event, arg):
    if event == "call":
        code = frame.f_code
        if code not in _SEEN:
            _SEEN.add(code)
            fn = code.co_filename
            if fn.startswith(_REPO_PREFIXES):
                EXECUTED.add((fn, getattr(code, "co_qualname", code.co_name), code.co_firstlineno))


_SEEN: set = set()
_DISABLE = None
_REPO_PREFIXES: tuple = ()
_ROOTS = ("", [])
_CWD = ""


def start():
    global _DISABLE, _REPO_PREFIXES, _ROOTS, _CWD
    if _state["started"]:
        return
    _state["started"] = True
    _CWD = os.getcwd()
    _ROOTS = _roots()
    repo = _ROOTS[0]
    # code filenames may be the path as given on sys.path (symlinks, relative)
    raw = os.environ["VALIDATION_REPO"]
    _REPO_PREFIXES = tuple({repo + os.sep, os.path.abspath(raw) + os.sep})
    out = os.environ["VALIDATION_TRACE_DIR"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"started-{os.getpid()}"), "w") as f:
        f.write(" ".join(sys.argv))
    if sys.version_info >= (3, 12):
        mon = sys.monitoring
        tool = None
        for t in (3, 4, 1, 2, 0, 5):
            if mon.get_tool(t) is None:
                tool = t
                break
        if tool is None:
            FLAGS.add("no_monitoring_tool")
            sys.setprofile(_profile)
            threading.setprofile(_profile)
        else:
            mon.use_tool_id(tool, "validation-trace")
            _state["tool"] = tool
            _DISABLE = mon.DISABLE
            mon.register_callback(tool, mon.events.PY_START, _on_start)
            mon.set_events(tool, mon.events.PY_START)
    else:
        sys.setprofile(_profile)
        threading.setprofile(_profile)
    sys.addaudithook(_audit)
    atexit.register(dump)


def _rel_or_abs(path):
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(_CWD, path))
    return full


def _stop():
    if _state.get("tool") is not None:
        try:
            sys.monitoring.set_events(_state["tool"], 0)
        except Exception:
            pass
    sys.setprofile(None)
    threading.setprofile(None)


def dump():
    _local.busy = True                 # the audit hook ignores the dump itself
    _stop()
    out = os.environ["VALIDATION_TRACE_DIR"]
    executed = sorted({(_rel_or_abs(f), q, n) for f, q, n in list(EXECUTED)})
    rec = dict(pid=os.getpid(), argv=sys.argv, python=sys.version.split()[0],
               executed=executed, reads=sorted(list(READS)), listings=sorted(list(LISTINGS)),
               children=list(CHILDREN), flags=sorted(list(FLAGS)))
    tmp = os.path.join(out, f".trace-{os.getpid()}.json")
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, os.path.join(out, f"trace-{os.getpid()}.json"))
