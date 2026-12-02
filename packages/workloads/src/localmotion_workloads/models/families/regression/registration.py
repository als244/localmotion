"""The small non-text model uses the same installed registration path."""

from localmotion_workloads.models.registration import Family

FAMILY = Family(
    name="regression",
    training="localmotion_workloads.models.families.regression.training:register",
)
