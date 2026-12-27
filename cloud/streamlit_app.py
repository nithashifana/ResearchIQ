import os
import sys
import runpy

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

os.environ["RESEARCHIQ_CLOUD"] = "true"

runpy.run_path(
    str(ROOT / "streamlit_app.py"),
    run_name="__main__"
)