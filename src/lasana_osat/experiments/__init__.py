"""Experiment definitions used by ``lasana_osat.trainer``."""

from lasana_osat.experiments.duration_residual import DurationResidualExperiment
from lasana_osat.experiments.fixed_count import FixedCountExperiment
from lasana_osat.experiments.full_video import FullVideoExperiment

EXPERIMENTS = {
    experiment.name: experiment
    for experiment in (
        FullVideoExperiment(),
        FixedCountExperiment(),
        DurationResidualExperiment(),
    )
}

__all__ = ["EXPERIMENTS"]
