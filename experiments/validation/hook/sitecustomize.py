"""Activated only when VALIDATION_TRACE_DIR is set (by study_gate.sh's gate_step):
records, for this Python process, which repository code objects executed and
which watched files it read. Every Python child inherits the environment and
records itself. Any pre-existing sitecustomize further down sys.path still runs."""
import os
import sys

if os.environ.get("VALIDATION_TRACE_DIR"):
    try:
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location(
            "_validation_tracer",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tracer.py"))
        _vt = _ilu.module_from_spec(_spec)
        sys.modules["_validation_tracer"] = _vt
        _spec.loader.exec_module(_vt)
        _vt.start()
    except Exception as e:      # the trace is then incomplete -> never reused
        try:
            os.makedirs(os.environ["VALIDATION_TRACE_DIR"], exist_ok=True)
            with open(os.path.join(os.environ["VALIDATION_TRACE_DIR"],
                                   f"hookerror-{os.getpid()}.txt"), "w") as f:
                f.write(repr(e))
        except OSError:
            pass

# chain to a sitecustomize that this one shadows (e.g. one shipped by the venv)
def _chain():
    import importlib.machinery
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    path = [p for p in sys.path if os.path.abspath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
    if spec is not None and spec.origin and os.path.abspath(spec.origin) != os.path.abspath(__file__):
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)


_chain()
del _chain
