"""Incremental validation: execution tracing, a step ledger and reuse decisions.

See docs/VALIDATION_PIPELINE.md. Nothing here changes what a check computes or
its tolerance; it decides only whether a check that already PASSED, with the
identical command, environment and inputs, must run again for a new commit.
"""
#: bump when the tracer or the decision logic changes meaning: records written by
#: another version are never reused
VERSION = 1
