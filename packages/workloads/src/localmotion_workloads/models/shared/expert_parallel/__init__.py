"""Resolve the factory path and source digest stored in earlier EP Programs."""

import sys

from localmotion_workloads.integrations import expert_parallel as resources

sys.modules[f"{__name__}.resources"] = resources
