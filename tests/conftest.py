import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

BASE = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "baseline.npz"))
