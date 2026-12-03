"""Dataset report generation (HTML, PDF, CSV, LaTeX tables).

The implementation lives in the ``AaltoAD.report`` submodules: ``cli`` (option
vocabulary and input normalization), ``load_results`` (reading result JSONs
and fitting the threshold blocks), ``metrics`` (metric lookup and
comparison), ``plot`` (prediction-error plots), ``loss_curves`` (training and
calibration loss plots), ``tables`` (summary tables and their HTML, PDF and
LaTeX output) and ``report`` (orchestration). ``generate_report`` takes the
parsed CLI namespace; tests import the implementation modules directly.
"""

from AaltoAD.report.report import generate_report
