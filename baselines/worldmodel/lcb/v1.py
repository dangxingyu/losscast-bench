import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from losscast_bench.evaluation.v1 import *  # noqa: F401,F403
from losscast_bench.evaluation.v1 import Target, score, paired_compare  # noqa: F401
