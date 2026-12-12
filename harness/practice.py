"""The stored originals of the practice cases, which a scratch run may read.

They are the original output and the states of the single steps of each practice case, under the store keys that
``harness.gpu.evaluate`` gives them, so a folder that holds them is a store of its own. Nothing of a hidden case is
in it: a key is copied only when it names a practice case by its id and the digest of its fields.

  python -m harness.practice <store> <target> <originals> <folder>
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness.errors import entry
from harness.workload import names, practice_cases
from harness.gpu.evaluate import original_key, state_key
from harness.store import open_store

THREADS = 16


def keys(store, target: str, originals: str) -> list[str]:
    """The keys under ``originals`` that belong to a practice case of a workload of ``target``."""
    cases = [case for workload in names(target) for case in practice_cases(target, workload)]
    outputs = {original_key(originals, case) for case in cases}
    states = tuple(state_key(originals, case, 0).rpartition("/")[0] + "/" for case in cases)
    return [key for key in store.keys(f"{originals}/") if key in outputs or key.startswith(states)]


def copy(store, target: str, originals: str, folder: Path) -> list[str]:
    """Writes the practice keys to ``folder``, each at its key, and returns them."""
    wanted = keys(store, target, originals)

    def write(key: str) -> None:
        path = folder / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(store.get(key))

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(write, wanted))
    return wanted


@entry
def main() -> None:
    uri, target, originals, folder = sys.argv[1:]
    print(len(copy(open_store(uri), target, originals, Path(folder))))


if __name__ == "__main__":
    main()
