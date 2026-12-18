import os, importlib.util
_spec = importlib.util.find_spec("mowl")  # locates the package without importing it (no JVM)
BOX2EL_LOSSES = os.path.join(os.path.dirname(_spec.origin), "nn", "el", "boxsquaredel", "losses.py")
