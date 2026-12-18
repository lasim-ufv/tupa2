# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Physical constants and unit conversions used by TUPÃ2.

All modules take their constants from here, so every calculation uses
one consistent set.

Sources
-------
- Elementary charge: exact by definition in the SI since 20 May 2019.
- Vacuum electric permittivity: CODATA 2022 recommended value
  (NIST SP 961, May 2024), 8.8541878188(14) x 10^-12 F/m.
"""

import math

ELEMENTARY_CHARGE = 1.602176634e-19      # C (exact, SI 2019)
VACUUM_PERMITTIVITY = 8.8541878188e-12   # F/m (CODATA 2022)
K_COULOMB = 1.0 / (4.0 * math.pi * VACUUM_PERMITTIVITY)   # N m^2 C^-2

ANGSTROM_TO_M = 1e-10                    # m per Angstrom
V_PER_M_TO_MV_PER_CM = 1e-8              # 1 MV/cm = 1e8 V/m
