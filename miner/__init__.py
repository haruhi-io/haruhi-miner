"""PoUW miner package. Import MinerWorker from miner.worker."""

__all__ = ["MinerWorker"]


def __getattr__(name: str):
    if name == "MinerWorker":
        from miner.worker import MinerWorker

        return MinerWorker
    raise AttributeError(name)