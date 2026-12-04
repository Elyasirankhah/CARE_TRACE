"""Run the synthetic audit from a source checkout.

    python examples/synthetic_audit.py

The passages and the treatment draw are generated in memory. No patient
file is opened, and no text is sent to an external model.
"""

from care_trace.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo"]))
