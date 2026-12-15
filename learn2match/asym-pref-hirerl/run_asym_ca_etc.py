"""CA-ETC on HireRL with asymmetric preferences.

Runs learn2match/ca-etc-hirerl/plot_batched_ca_etc_baseline.py with the
asymmetric env, exploration scores and metrics (asym_ca_etc.install). Same
flags and outputs, plus cumulative_sides.csv.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", ".."),
           os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "ca-etc-hirerl")):
    sys.path.insert(0, _p)

import plot_batched_ca_etc_baseline  # noqa: E402
from asym_ca_etc import install  # noqa: E402

install(plot_batched_ca_etc_baseline)


def _drop_oversized(figs):
    """Remove the figures PIL would refuse to open.

    The seed-0 match timeline is 10 px wide per period, so 100x100 at
    T = 20,000 is 200,000 x 3,500 px. wandb.Image then raises PIL's
    DecompressionBombError, and the run dies before it writes its CSVs, which
    come after the figures. Such a figure is unreadable anyway.
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    limit = Image.MAX_IMAGE_PIXELS
    for name in list(figs):
        w, h = figs[name].get_size_inches() * figs[name].dpi
        if limit is not None and w * h > 2 * limit:
            print(f"  skipped {name}: {int(w):,} x {int(h):,} px is too large to draw")
            plt.close(figs.pop(name))
    return figs


_make_batched_figures = plot_batched_ca_etc_baseline.make_batched_figures
plot_batched_ca_etc_baseline.make_batched_figures = (
    lambda history, config: _drop_oversized(_make_batched_figures(history, config)))

if __name__ == "__main__":
    plot_batched_ca_etc_baseline.main()
