"""Values that a process holds for the rest of its life: in a warm session (``harness.gpu.session``), for every later
script too. Each value is held with a fingerprint of the arrays and tensors that scripts share, and ``changed`` drops
a value whose shared arrays or tensors a script changed in place, so that the next script makes it again.

Two kinds of value are held:

- The weights that the loaders of ``LOADERS`` read from a file or a folder under ``$WEIGHTS_DIR``. In a warm session
  (``install``) the weights are read once, and each call with the same arguments gets its own copy of what the first
  read (``copy_of``), so that the code may change what it loads, such as a model's layers, hooks or the device of its
  weights, without changing what the next script gets. What the code does with the weights runs again in each script.
- The values that a script keeps with ``bench.keep``, each under its name and the version of the code that made it.
  Each call gets the value itself.
"""

import copy
import functools
import hashlib
import importlib.abc
import importlib.util
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

# A module, and the functions in it that read the weights in the file or the folder that their first argument names
LOADERS = {"safetensors.torch": ("load_file",), "safetensors.numpy": ("load_file",), "torch": ("load",),
           "transformers.modeling_utils": ("PreTrainedModel.from_pretrained",),
           "diffusers.models.modeling_utils": ("ModelMixin.from_pretrained",)}
PATH_ARGUMENTS = ("filename", "f", "pretrained_model_name_or_path")
CHUNK = 1 << 23  # 8-byte words of an array or a tensor summed at a time


@dataclass
class Held:
    value: Any
    version: str
    fingerprint: str
    copied: bool = False  # each call gets a copy, which shares only the tensors outside host memory


HELD: dict[str, Held] = {}
ATOMIC = (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType, str, bytes, int,
          float, complex, bool, type(None))


def keep(name: str, make: Callable[[], Any], version: str = "", copied: bool = False) -> Any:
    """The value held under ``name``, made with ``make`` when there is none or when it was made for another
    ``version``. ``copied``: the caller hands out only copies of it (``copy_of``)."""
    if name not in HELD or HELD[name].version != version:
        HELD.pop(name, None)  # the earlier value can go before the next is made
        value = make()
        HELD[name] = Held(value, version, fingerprint(value, host=not copied), copied)
    return HELD[name].value


def changed() -> list[str]:
    """Drops the held values whose shared arrays or tensors changed since they were made, and returns their names."""
    names = [name for name, held in HELD.items()
             if fingerprint(held.value, host=not held.copied) != held.fingerprint]
    for name in names:
        del HELD[name]
    return names


def on_host(item: Any) -> bool:
    """Whether ``item``, an array or a tensor, is in host memory."""
    return isinstance(item, np.ndarray) or item.device.type == "cpu"


def copy_of(value: Any) -> Any:
    """A copy of ``value`` for one script: of every object in it, such as the modules of a model with their hooks,
    and of its arrays and tensors in host memory, which costs host memory and a copy at its bandwidth. A plain tensor
    on a device is shared, so that the copy takes no device memory: a script that writes into it changes the held
    value, which ``changed`` then drops."""
    torch = sys.modules.get("torch")
    memo: dict[int, Any] = {}
    seen, left = set(), [value]
    while torch is not None and left:
        item = left.pop()
        if isinstance(item, ATOMIC) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, (np.ndarray, torch.Tensor)):
            if not on_host(item) and type(item) in (torch.Tensor, torch.nn.Parameter) and item.is_leaf:
                shared = item.detach()
                if type(item) is torch.nn.Parameter:
                    shared = torch.nn.Parameter(shared, requires_grad=item.requires_grad)
                shared.__dict__.update(item.__dict__)
                memo[id(item)] = shared  # its own object, so that the script may give it other data
        elif isinstance(item, dict):
            left.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            left.extend(item)
        elif hasattr(item, "__dict__"):
            left.extend(vars(item).values())
    return copy.deepcopy(value, memo)


def fingerprint(value: Any, host: bool = True) -> str:
    """A digest of the arrays and tensors in ``value``, found in dicts, lists and tuples, in the attributes of other
    objects and in the state of a torch module: their names, shapes, types and bytes. It is the same on every
    device. ``host``: with those in host memory."""
    parts = []
    seen: dict[int, Any] = {}  # each object walked, kept alive so that its id stays its own

    def walk(item, where: str) -> None:
        torch = sys.modules.get("torch")
        if isinstance(item, ATOMIC) or id(item) in seen:
            return
        seen[id(item)] = item
        if isinstance(item, dict):
            for key in sorted(item, key=str):
                walk(item[key], f"{where}/{key}")
        elif isinstance(item, (list, tuple)):
            for index, part in enumerate(item):
                walk(part, f"{where}/{index}")
        elif isinstance(item, np.ndarray):
            if host:
                parts.append(f"{where} {item.dtype} {item.shape} {array_sums(item)}")
        elif torch is not None and isinstance(item, torch.Tensor):
            if host or not on_host(item):
                parts.append(f"{where} {item.dtype} {tuple(item.shape)} {tensor_sums(torch, item)}")
        elif torch is not None and isinstance(item, torch.nn.Module):
            walk(dict(item.state_dict()), where)
        elif hasattr(item, "__dict__"):
            walk(vars(item), where)

    walk(value, "")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def array_sums(array: np.ndarray) -> tuple[int, int, str]:
    """The sum of the 8-byte words of ``array``, their sum weighted by their place, which also changes when two
    move, both modulo 2**64, and the bytes after the last whole word. Summing words, not bytes, keeps the
    fingerprint of the weights of a model on a CPU to a fraction of a second per GB."""
    data = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    end = data.size // 8 * 8
    words = data[:end].view(np.int64)
    weights = np.arange(min(CHUNK, words.size), dtype=np.int64) % 251 + 1
    total = placed = 0
    for start in range(0, words.size, CHUNK):
        part = words[start:start + CHUNK]
        total, placed = total + int(part.sum()), placed + int((part * weights[:part.size]).sum())
    return total % 2**64, placed % 2**64, data[end:].tobytes().hex()


def tensor_sums(torch, tensor) -> tuple[int, int, str]:
    """``array_sums`` of a tensor, on its own device. A tensor without data (on the meta device) has none."""
    if tensor.device.type == "meta":
        return 0, 0, ""
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    end = data.numel() // 8 * 8
    words = data[:end] if data.storage_offset() % 8 == 0 else data[:end].clone()
    words = words.view(torch.int64)
    weights = torch.arange(min(CHUNK, words.numel()), device=data.device, dtype=torch.int64) % 251 + 1
    total = placed = torch.zeros((), dtype=torch.int64, device=data.device)
    for start in range(0, words.numel(), CHUNK):
        part = words[start:start + CHUNK]
        total = total + part.sum()
        placed = placed + (part * weights[:part.numel()]).sum()
    return int(total) % 2**64, int(placed) % 2**64, bytes(data[end:].tolist()).hex()


def weight_path(args: tuple, kwargs: dict) -> Path | None:
    """The file or the folder under ``$WEIGHTS_DIR`` that a call of a loader reads, or None."""
    given = args[0] if args else next((kwargs[key] for key in PATH_ARGUMENTS if key in kwargs), None)
    if not os.environ.get("WEIGHTS_DIR") or not isinstance(given, (str, os.PathLike)):
        return None
    path = Path(given).resolve()
    return path if path.is_relative_to(Path(os.environ["WEIGHTS_DIR"]).resolve()) else None


def remembered(name: str, read: Callable, args: tuple, kwargs: dict) -> Any:
    """A copy of what ``read`` returns, held when the call reads the weights under ``$WEIGHTS_DIR``. What cannot be
    copied goes to this call itself and is read again by the next."""
    path = weight_path(args, kwargs)
    if path is None:
        return read(*args, **kwargs)
    rest = [repr(arg) for arg in args[1:]] + [f"{key}={value!r}" for key, value in sorted(kwargs.items())
                                              if key not in PATH_ARGUMENTS]
    key = f"{name}({', '.join([str(path), *rest])})"
    value = keep(key, lambda: read(*args, **kwargs), copied=True)
    try:
        return copy_of(value)
    except Exception as error:
        del HELD[key]
        print(f"harness: the warm session cannot copy {key} ({error!r}), so the next script reads it again",
              file=sys.stderr)
        return value


def patch(module, names: tuple[str, ...]) -> None:
    """Makes the loaders ``names`` of ``module`` hold what they read."""
    for name in names:
        owner_name, _, function = name.rpartition(".")
        owner = getattr(module, owner_name, None) if owner_name else module
        inner = vars(owner).get(function) if owner is not None else None
        if inner is None or getattr(inner, "held", False):
            continue
        if isinstance(inner, classmethod):
            read = inner.__func__

            def call(cls, *args, read=read, function=function, **kwargs):
                return remembered(f"{cls.__module__}.{cls.__qualname__}.{function}",
                                  lambda *a, **k: read(cls, *a, **k), args, kwargs)

            wrapped = classmethod(functools.wraps(read)(call))
            wrapped.held = True
        else:
            def wrapped(*args, inner=inner, label=f"{module.__name__}.{name}", **kwargs):
                return remembered(label, inner, args, kwargs)

            wrapped = functools.wraps(inner)(wrapped)
            wrapped.held = True
        setattr(owner, function, wrapped)


class Patcher(importlib.abc.MetaPathFinder):
    """Patches the loaders of a module of ``LOADERS`` as soon as it is imported."""

    def find_spec(self, name, path, target=None):
        if name not in LOADERS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                patch(module, LOADERS[name])

            spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """Makes the loaders hold what they read in this process: those imported now, and those imported later."""
    if not any(isinstance(finder, Patcher) for finder in sys.meta_path):
        sys.meta_path.insert(0, Patcher())
    for name, names in LOADERS.items():
        if name in sys.modules:
            patch(sys.modules[name], names)
