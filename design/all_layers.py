"""Compatibility entry point for the independent layout checks."""
import runpy
from pathlib import Path
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("verify_layouts.py")),run_name="__main__")
