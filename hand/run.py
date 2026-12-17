"""Photos of a hand resting on the calib.io board -> watertight metric hand mesh: output/hand.ply / .obj / .stl (mm,
board at z = 0) and output/hand_scan.ply (the measured surface before hole filling).

    python hand/run.py <photo folder>      e.g. example/photos
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
if len(sys.argv) != 2:
    sys.exit(__doc__)
photos = Path(sys.argv[1]).resolve()
shutil.rmtree(HERE.parent / "output" / "work", ignore_errors=True)  # the steps cache their results in output/work/
for stage in (["calib.py", str(photos)], ["masks.py"], ["splat.py"], ["solid.py"]):
    print(f"== {stage[0]}", flush=True)
    subprocess.run([sys.executable, str(HERE / stage[0]), *stage[1:]], check=True)
