"""Errors raised by the isolated dataset manager."""


class DatasetManagerError(RuntimeError):
    """A dataset-manager operation cannot continue."""


class StorePathError(DatasetManagerError):
    """A path would write outside the isolated store or into protected SOC data."""


class LeakageError(DatasetManagerError):
    """A split would fit or tune on protected test data."""
