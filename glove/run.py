"""Hand mesh -> fingerless glove with the bands pattern for a Shima Seiki SWG091N2: output/glove.ks (KnitScript)
and output/glove.k (knitout).

    python glove/run.py <hand mesh in mm>      e.g. example/hand.ply
"""
import sys
import warnings
from pathlib import Path
warnings.simplefilter("ignore")
import scan
from glove import GloveSize, tubes_from_analysis, write_glove

if len(sys.argv) != 2:
    sys.exit(__doc__)
out = Path(__file__).parents[1] / "output"
out.mkdir(exist_ok=True)
size = GloveSize()
write_glove(tubes_from_analysis(scan.analyze(*scan.load(sys.argv[1])), size), size, out / "glove.k")
