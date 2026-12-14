#!/usr/bin/env python3
#Marcelo D. Polêto - mdpoleto[at]ufv.br
#Dec 2026

"""Run TUPÃ2 from a source checkout without installing it.

    python TUPA2.py -top system.psf -traj traj.dcd -config config.conf

After installation (pip or conda), use the ``tupa2`` command instead.
"""

from tupa2.cli import main

if __name__ == "__main__":
    main()
