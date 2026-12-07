from collections import defaultdict
from collections.abc import Callable, Iterable

import torch

from slime.utils import accelerator

_SourceGetter = Callable[[], Iterable[tuple[str, torch.Tensor]]]


class TensorBackuper:
    def __init__(self, source_getter: _SourceGetter):
        self._source_getter = source_getter
        self._backups: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)

    @property
    def backup_tags(self):
        return list(self._backups)

    def get(self, tag: str):
        return self._backups[tag]

    @torch.no_grad()
    def backup(self, tag: str) -> None:
        backup_dict = self._backups[tag]
        for name, param in self._source_getter():
            if name not in backup_dict:
                backup_dict[name] = torch.empty_like(param, device=torch.device("cpu"), pin_memory=True)
            backup_dict[name].copy_(param.detach(), non_blocking=True)
        accelerator.synchronize()

    @torch.no_grad()
    def copy(self, *, src_tag: str, dst_tag: str):
        for name in self._backups[dst_tag]:
            self._backups[dst_tag][name].copy_(self._backups[src_tag][name])

    @torch.no_grad()
    def restore(self, tag: str) -> None:
        backup_dict = self._backups[tag]
        for name, param in self._source_getter():
            assert name in backup_dict
            param.copy_(backup_dict[name], non_blocking=True)
        accelerator.synchronize()

    @torch.no_grad()
    def assert_matches(self, tag: str) -> dict:
        """Check every live parameter/buffer byte against the intended snapshot.

        This is intentionally an opt-in startup gate, not a per-step copy.
        Comparing bytes also avoids treating NaN payloads as unequal to themselves.
        """
        backup_dict = self._backups[tag]
        seen = set()
        count = num_bytes = 0
        for name, param in self._source_getter():
            if name in seen or name not in backup_dict:
                raise RuntimeError(f"Invalid live weight identity: {name}")
            seen.add(name)
            expected = backup_dict[name]
            actual = param.detach().contiguous().cpu()
            if actual.shape != expected.shape or actual.dtype != expected.dtype or not torch.equal(
                actual.reshape(-1).view(torch.uint8), expected.contiguous().reshape(-1).view(torch.uint8)
            ):
                raise RuntimeError(f"Live weight differs from {tag} snapshot: {name}")
            count += 1
            num_bytes += actual.numel() * actual.element_size()
        if not count or seen != set(backup_dict):
            raise RuntimeError(f"Incomplete live/{tag} weight snapshot")
        return {"tag": tag, "tensor_count": count, "bytes_compared": num_bytes, "status": "PASS"}
