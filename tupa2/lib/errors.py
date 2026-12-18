# Marcelo D. Polêto - mdpoleto[at]ufv.br
# Dec 2026

"""Errors that TUPÃ2 reports to the user."""


class TupaError(ValueError):
    """A problem with the user's input (configuration, files, selections...).

    The ``tupa2`` command prints only the message of a TupaError, without a
    Python traceback (``--dev`` shows the traceback). Any other exception
    is unexpected - a bug - and keeps its full traceback.
    """
