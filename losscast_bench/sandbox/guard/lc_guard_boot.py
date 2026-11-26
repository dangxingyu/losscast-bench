"""Entry point used by the sandbox: make sure the guard is active, then run the user's script as __main__."""
import runpy
import sys

if "sitecustomize" not in sys.modules or not hasattr(sys.modules["sitecustomize"], "T1PolicyError"):
    sys.stderr.write("lc-sandbox: guard not loaded; refusing to run\n")
    sys.exit(97)
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, __import__("os").path.dirname(script))
runpy.run_path(script, run_name="__main__")
