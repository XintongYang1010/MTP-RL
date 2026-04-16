import asyncio
import functools
import os

import ray
from ray.util.placement_group import placement_group, placement_group_table

from .local_python_sandbox import PythonInterpreter
from .lcb_sandbox import LCBPythonInterpreter

_SANDBOX_PER_ACTOR = int(os.getenv("SANDBOX_PER_ACTOR", "1"))


def create_distributed_sandbox_placement_groups(num_sandbox_actors):
    bundles = [{"CPU": 1} for _ in range(num_sandbox_actors)]
    pg = placement_group(bundles, strategy="SPREAD")

    ray.get(pg.ready())
    pg_info = placement_group_table(pg)

    node_ids = set()
    for bundle_idx, node_id in pg_info["bundles_to_node_id"].items():
        node_ids.add(node_id)

    assert len(node_ids) == len(bundles), f"Expected {len(bundles)} different nodes, but got {len(node_ids)} nodes"
    return pg


@ray.remote(
    num_cpus=1,
    num_gpus=0,
    max_concurrency=_SANDBOX_PER_ACTOR,
)
class PythonRayActor:
    def __init__(self):
        self._interp = PythonInterpreter()
        self._lcb_interp = LCBPythonInterpreter()
        self._loop = asyncio.get_running_loop()

    async def run(self, code: str, stdin: str = "", callback=None, timeout: int = 5, use_lcb_sandbox: bool = False):
        if use_lcb_sandbox:
            fn = functools.partial(self._lcb_interp, code=code, stdin=stdin, callback=callback, timeout=timeout)
        else:
            fn = functools.partial(self._interp, code=code, stdin=stdin, callback=callback, timeout=timeout)
        return await self._loop.run_in_executor(None, fn)


class DistributedPythonInterpreter:
    def __init__(self):
        num_actors = int(os.getenv("MLP_WORKER_NUM", 1))
        pg = create_distributed_sandbox_placement_groups(num_actors)

        self.actors = [
            PythonRayActor.options(
                num_cpus=1,
                num_gpus=0,
                placement_group=pg,
            ).remote()
            for _ in range(num_actors)
        ]
        self._idx = 0
        print(
            f"Created distributed python interpreter with {len(self.actors)} actors, each actor has {_SANDBOX_PER_ACTOR} sandboxes"
        )

    async def __call__(self, code: str, stdin: str = "", callback=None, timeout: int = 5, use_lcb_sandbox=False):
        actor = self.actors[self._idx]
        self._idx = (self._idx + 1) % len(self.actors)
        return await actor.run.remote(
            code=code, stdin=stdin, callback=callback, timeout=timeout, use_lcb_sandbox=use_lcb_sandbox
        )
