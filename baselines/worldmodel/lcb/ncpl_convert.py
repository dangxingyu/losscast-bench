import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from losscast_bench.evaluation.ncpl_convert import *  # noqa: F401,F403
from losscast_bench.evaluation.ncpl_convert import to_ncpl, family_from_request  # noqa: F401
