"""dmtools: support code for the distributed-multipoles tutorial.

All conventions follow A. J. Stone, *The Theory of Intermolecular Forces*,
2nd ed. (OUP, 2013): real, Racah-normalised regular solid harmonics R_lk,
components ordered 0, 1c, 1s, 2c, 2s, ..., lc, ls within each rank l, and
atomic units throughout.
"""

__version__ = "0.1.0"

from . import harmonics  # noqa: F401
from . import moments  # noqa: F401
from .moments import SiteMultipoles  # noqa: F401
from . import potential  # noqa: F401
from . import interaction  # noqa: F401
from . import units, io_formats  # noqa: F401,E401
from . import geometry  # noqa: F401,E402
# psi4_driver and horton_driver are imported on demand (they need Psi4 / horton-part):
#   from dmtools import psi4_driver, horton_driver
from . import references  # noqa: F401,E402
