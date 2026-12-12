"""Where an evaluation runs: on this machine, or in a fresh Modal sandbox with one GPU or several (``B200:8``).

A runner takes jobs for ``harness.gpu.evaluate``. The ``arms`` of a job name local folders of inference code.
It also runs the agent's scripts (``harness.gpu.scratch``), and on this machine in a warm session of the campaign
(``harness.gpu.warm``) when a request says ``warm``. Its ``scratch`` returns the result and the paid run, and
the caller records the spend. The scripts of one campaign share a home folder that outlives their sandboxes: on Modal
an archive on a volume of the campaign (``scratch_volume``), on this machine a folder (``LocalRunner.home``). Only the agent's own
scripts ever see it, so it holds nothing about a hidden case. A script also reads the practice part of the
stored originals (``harness.practice``): on Modal a volume for each store prefix of originals (``practice_volume``),
which a CPU sandbox with the store's keys fills once and the script's sandbox mounts read-only, on this machine a
copy for each run.
"""

import atexit
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from harness import machine, practice
from harness.adapter import TARGETS, load_target
from harness.config import AWS_KEYS, MODAL_APP, ROOT, WEIGHTS_VOLUME, dollars_per_second, gpu_type, modal_name
from harness.errors import ERROR_TAIL, LOG_TAIL, HarnessError
from harness.gpu import scratch
from harness.gpu.arm import machine_root, unreadable, unreadable_message
from harness.gpu.place import latest, sync
from harness.gpu.processes import SCRATCH_USER
from harness.gpu.warm import WarmSession, end_abandoned, new_folder
from harness.records import record_spend
from harness.store import open_store


@dataclass(frozen=True)
class Run:
    gpu: str
    seconds: float
    dollars: float
    log: str


def confirm(gpu: str | None, yes: bool, more: str | None = None) -> None:
    """Says what a paid Modal run costs, on ``gpu`` or on a CPU when it is None, and asks the person at the terminal
    to go on. ``yes`` skips the question. With no terminal to ask on, and no ``yes``, the command stops."""
    if gpu is None:
        line = "Paid Modal run on a CPU"
    else:
        name, count = gpu_type(gpu)
        line = f"Paid Modal run on {count}x {name} at ${dollars_per_second(gpu) * 3600:.2f} per hour"
    line += f"; {more}." if more else "."
    if yes:
        return print(line, flush=True)
    if not sys.stdin.isatty():
        raise SystemExit(f"{line} No terminal to ask on: pass --yes to start it.")
    print(line)
    if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("Nothing was started.")


def scratch_volume(campaign: str) -> str:
    """The Modal volume that holds the home folder of the scratch runs of a campaign."""
    return modal_name(f"scratch-{campaign}")


def modal_app():
    """The Modal app of every sandbox. Modal makes it when it is missing."""
    import modal

    return modal.App.lookup(modal_name(MODAL_APP), create_if_missing=True)


def practice_volume(originals: str) -> str:
    """The Modal volume that holds the practice part of the originals under the store prefix ``originals``
    (``harness.practice``). It lasts: the originals under one prefix never change."""
    return modal_name("practice-" + re.sub(r"[^\w.-]", "-", originals.removeprefix("originals/")))


PRACTICE_KEYS = "keys.json"  # in the practice volume: the keys that it holds, written after them

# Downloads the weight files: the repository, the file patterns as JSON, the folder, and the revision or "".
DOWNLOAD = ("from huggingface_hub import snapshot_download; import sys, json; "
            "print(snapshot_download(sys.argv[1], allow_patterns=json.loads(sys.argv[2]), local_dir=sys.argv[3], "
            "revision=sys.argv[4] or None))")


# The folder of the campaign's scripts, with their home folder and the code that they run from (``kept`` of
# ``harness.gpu.scratch``), is on the sandbox's own disk, and the volume keeps it as one archive. Tools such as ninja
# compare the times of files to the nanosecond, and the volume changes the time of a file a little after it is
# written; the archive keeps the exact times. It is written again only when it was restored and a file of it changed,
# and replaced only when it is complete; ``sync`` commits it before the sandbox ends.
KEPT = "/scratch/campaign"
LIST_HOME = f"find {KEPT} ! -type d -printf '%P %s %T@\\n' | sort"
RESTORE_HOME = (f"mkdir -p {KEPT}/home /scratch/harness && tar -xf /scratch/harness.tar -C /scratch/harness && "
                f"{{ [ ! -f /scratch/kept/campaign.tar ] || tar -xpf /scratch/kept/campaign.tar -C {KEPT}; }} && "
                f"{LIST_HOME} > /scratch/run/home.list")
SAVE_HOME = (f"[ ! -f /scratch/run/home.list ] || {LIST_HOME} | cmp -s - /scratch/run/home.list || "
             f"{{ tar --format=posix -cf /scratch/kept/campaign.tar.part -C {KEPT} . && "
             "mv /scratch/kept/campaign.tar.part /scratch/kept/campaign.tar && sync /scratch/kept; }")


def filled(arguments: tuple[str, ...], weights: str, job: str) -> list[str]:
    """The arguments of a script of ``python``, with the folders of the runner in place of ``{weights}`` and
    ``{job}``."""
    return [argument.replace("{weights}", weights).replace("{job}", job) for argument in arguments]


def runtime(target: str) -> dict:
    return json.loads((TARGETS / target / "runtime.json").read_text())


# Fails the image build when installing the kernel tools changed the version of any package that was there before.
SAME_PACKAGES = ("import sys; before, after = (set(open(name).read().split()) for name in sys.argv[1:]); "
                 "sys.exit(f'the kernel tools changed {sorted(before - after)}' if before - after else 0)")


DISTRO = "debian12"  # the system of the Modal image (debian_slim), as NVIDIA's package repositories name it


def for_distro(commands: list[str], distro: str) -> list[str]:
    """The commands of the kernel tools for one system: ``{distro}`` becomes its name in NVIDIA's package
    repositories, such as debian12 or ubuntu2204."""
    return [command.replace("{distro}", distro) for command in commands]


def tool_commands(tools: dict, folder: str = "/opt", cuda_home: str = "/usr/local/cuda",
                  distro: str = DISTRO) -> list[str]:
    """The commands that install the kernel tools of a runtime next to its pinned packages, with the lists of
    packages in ``folder``.

    Every package that is installed already is a constraint, so pip installs only packages that are new. The CUDA
    toolkit of the pip wheels (``nvidia/<cuda>``, for example ``nvidia/cu13``) becomes ``cuda_home``, where
    ``torch.utils.cpp_extension`` looks for ``nvcc`` and the headers, and ``libcudart.so`` links to the CUDA runtime
    that it holds, of any major version. The runtime's own ``commands`` run last, for tools that pip does not have,
    for the system ``distro`` (``for_distro``).
    """
    packages = " ".join(shlex.quote(package) for package in tools["pip"])
    cuda = f"$(python -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], \"{tools['cuda']}\"))')"
    pinned, made = shlex.quote(f"{folder}/pinned.txt"), shlex.quote(f"{folder}/tools.txt")
    home = shlex.quote(cuda_home)
    return [f"pip freeze --all > {pinned}",
            f"pip install --no-cache-dir -c {pinned} {packages}",
            f"pip freeze --all > {made}",
            f"python -c {shlex.quote(SAME_PACKAGES)} {pinned} {made}",
            f"ln -s {cuda} {home}",
            f"ln -s lib {home}/lib64 && "
            f"ln -s \"$(cd {home}/lib && ls libcudart.so.* | head -1)\" {home}/lib/libcudart.so",
            *for_distro(tools.get("commands", []), distro)]


def gpu_image(target: str):
    """The image of the GPU box of a target: its pinned packages, and its kernel tools in layers on top."""
    import modal

    settings = runtime(target)
    image = modal.Image.debian_slim(python_version=settings["python"]).pip_install(
        *settings["pip"], extra_index_url=settings.get("extra_index_url"))
    if tools := settings.get("kernel_tools"):  # layers on top, so the layer of the pinned packages stays as it is
        image = image.apt_install(*tools["apt"]).run_commands(*tool_commands(tools))
    return image


class LocalRunner:
    """Runs on this machine. For a target with a runtime.json, a run uses the target's GPU Python (``sinter setup``),
    the weights in the machine's folder and every GPU of the machine, whose type is the GPU name of the run. The
    GPUs of the machine cost nothing that the harness counts. One run at a time holds the GPUs, so that no run
    times while another uses them; on a CPU too, since a run ends every process of the user of its arms. A target
    without a runtime runs on the CPU, in the harness's own Python.

    Like a Modal sandbox, a run gets a copy of the harness and of the code of its arms, in a folder that the user of
    the code under test can read, wherever the repository is.

    A script can run in the warm session of its campaign, which lasts between scripts. Any other GPU run sets the
    sessions aside first, so that their GPU memory is free (``WarmSession.set_aside``)."""

    warm = True  # it runs scripts in warm sessions
    shared = True  # its GPU runs take turns on the GPUs of the machine

    def __init__(self, store: str, target: str | None = None, gpu: str | None = None, timeout_s: int = 1800,
                 homes: Path | None = None):
        self.store, self.timeout_s = store, timeout_s
        self.homes = homes or machine.scratch_homes()  # one home folder for each campaign
        self.sessions: dict[str, WarmSession] = {}  # the warm session of each campaign
        atexit.register(self.close)
        end_abandoned()  # those of a harness that was killed, which hold GPU memory
        self.interpreter, self.gpu, self.weights = Path(sys.executable), "cpu", None
        if target and (TARGETS / target / "runtime.json").exists():
            from harness.install import gpu_python

            if not (python := gpu_python(target)):
                raise HarnessError(f"This machine has no GPU Python for {target}. Run: sinter setup --target {target}")
            if not (found := machine.gpu_name()):
                raise HarnessError("This machine has no NVIDIA GPU that nvidia-smi lists.")
            self.interpreter, self.gpu, self.weights = python, found, machine.weights_dir()
        if gpu and gpu != self.gpu:
            raise HarnessError(f"The run is for {gpu}, and this machine has {self.gpu}. --gpu picks a Modal GPU, with "
                             "--modal; CUDA_VISIBLE_DEVICES limits the GPUs of this machine.")

    @property
    def price(self) -> float:
        """Dollars per second: none for the GPUs of the machine, and the price list's CPU price otherwise."""
        return 0.0 if self.weights else dollars_per_second(self.gpu)

    def check_readable(self, paths: list) -> None:
        """Raises a HarnessError when the user of the code under test cannot read the GPU Python or ``paths``."""
        if path := unreadable(paths, str(self.interpreter)):
            raise HarnessError(unreadable_message(path))

    def stage(self, folder: Path, target: str, arms: list[str]) -> dict[str, str]:
        """Puts the harness in ``folder/harness`` and a copy of each arm's code in ``folder/code/<n>``. Returns the
        copy of each arm."""
        folder.chmod(0o755)  # the user of the code under test reads it
        copies = {arm: folder / "code" / str(index) for index, arm in enumerate(sorted(set(arms)))}
        for path, data in [(folder / "harness", harness_tar(target))] + [
                (copy, tar_bytes(Path(arm))) for arm, copy in copies.items()]:
            path.mkdir(parents=True)
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                tar.extractall(path, filter="data")
        self.check_readable([folder / "harness", *copies.values()])
        return {arm: str(copy) for arm, copy in copies.items()}

    def call(self, folder: Path, module: str, request: Path) -> tuple[str, bool]:
        """Runs ``python -m <module> <request>`` in the copy of the harness, with the time limit of the runner.
        Returns what it printed and whether it reached the limit; the processes that it started end with it."""
        env = os.environ | {"PYTHONPATH": str(folder / "harness")}
        env |= {"WEIGHTS_DIR": str(self.weights)} if self.weights else {}
        with tempfile.TemporaryFile() as printed:
            process = subprocess.Popen([str(self.interpreter), "-m", module, str(request)], cwd=folder / "harness",
                                       env=env, stdout=printed, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.wait(timeout=self.timeout_s)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            printed.seek(0)
            return printed.read().decode(errors="replace"), timed_out

    def run(self, jobs: list[dict], turn: machine.Turn = machine.Turn()) -> Run:
        with machine.hold_gpus(turn=turn), tempfile.TemporaryDirectory() as folder:
            self.set_aside()
            start, folder = time.time(), Path(folder)
            copies = self.stage(folder, jobs[0]["target"], [arm for job in jobs for arm in job["arms"].values()])
            request = folder / "jobs.json"
            request.write_text(json.dumps([job | {"store": self.store,
                                                  "arms": {name: copies[arm] for name, arm in job["arms"].items()}}
                                           for job in jobs]))
            request.chmod(0o600)
            log, timed_out = self.call(folder, "harness.gpu.evaluate", request)
            if timed_out:
                log += f"\nthe run reached its time limit of {self.timeout_s} s and was stopped"
        seconds = time.time() - start
        return Run(self.gpu, seconds, 0.0, log)  # the CPU of this machine is not counted

    def python(self, script: str, files: dict[str, str], *arguments: str, timeout_s: int = 900,
               gpu: bool = False) -> str:
        """Runs a Python script in the GPU Python, as ``ModalRunner.python`` runs it in the image, with ``files``
        next to it. Returns what it printed. With ``gpu``, it waits until no other GPU run holds the GPUs."""
        with machine.hold_gpus(gpu and self.weights is not None), tempfile.TemporaryDirectory() as job:
            if gpu:
                self.set_aside()
            for name, text in ({"script.py": script} | files).items():
                (Path(job) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(job) / name).write_text(text)
            env = os.environ | ({"WEIGHTS_DIR": str(self.weights)} if self.weights else {})
            done = subprocess.run([str(self.interpreter), f"{job}/script.py",
                                   *filled(arguments, str(self.weights or ""), job)],
                                  capture_output=True, text=True, timeout=timeout_s, env=env)
        if done.returncode:
            raise RuntimeError(done.stderr[-LOG_TAIL:])
        return done.stdout

    def home(self, campaign: str) -> Path:
        """The home folder of the scripts of a campaign. Next to it, ``code`` and ``best`` hold the code that a script
        runs from (``harness.gpu.scratch``)."""
        return self.homes / campaign / "home"

    def scratch(self, request: dict, turn: machine.Turn = machine.Turn()) -> tuple[dict, Run]:
        self.check_readable([request["code"], *([request["best"]] if request.get("best") else [])])
        home = self.home(request["campaign"])
        home.mkdir(parents=True, exist_ok=True)
        home.parent.chmod(0o755)  # the user of the scripts reads the code next to its home
        # Every script holds the lock, also on a CPU: the end of one script acts on every process of its user.
        with machine.hold_gpus(turn=turn):
            start = time.time()
            result = self.warm_run(request, home) if request.get("warm") else self.cold_run(request, home)
        seconds = time.time() - start
        return result, Run(self.gpu, seconds, seconds * self.price, "")

    def cold_run(self, request: dict, home: Path) -> dict:
        """Runs a script in a process of its own."""
        self.set_aside()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.stage(folder, request["target"], [])
            sent = folder / "request.json"
            sent.write_text(json.dumps(request | {"home": str(home), "kept": str(home.parent)}
                                       | self.practice(request, folder)))
            printed, timed_out = self.call(folder, "harness.gpu.scratch", sent)
            lines = printed.strip().splitlines()
            try:
                return json.loads(lines[-1])
            except (IndexError, ValueError):
                if timed_out:
                    return {"harness_error": f"the script reached the runner's time limit of {self.timeout_s} s "
                                             f"and was stopped: {printed[-ERROR_TAIL:]}"}
                return {"harness_error": f"the script runner printed no result: {printed[-ERROR_TAIL:]}"}

    def practice(self, request: dict, folder: Path) -> dict:
        """``practice``, a copy in ``folder`` of the stored originals of the practice cases, when there are any."""
        if request.get("originals") and practice.copy(open_store(self.store), request["target"],
                                                      request["originals"], folder / "practice"):
            return {"practice": str(folder / "practice")}
        return {}

    def warm_run(self, request: dict, home: Path) -> dict:
        """Runs a script in the warm session of its campaign, which starts when it has none. The script runs its code
        and the best's from the fixed folders next to the home folder, as a cold script does, where a file whose bytes
        did not change keeps its time (``harness.gpu.place``)."""
        session = self.sessions.get(request["campaign"])
        if session is None:
            folder = new_folder()
            folder.chmod(0o755)
            self.stage(folder, request["target"], [])
            given = {key: value for key, value in request.items() if key != "best"} | self.practice(request, folder)
            (folder / "tmp").mkdir()
            env = scratch.environment(given, [str(folder / "harness")], home, folder) | {"TMPDIR": str(folder / "tmp")}
            env |= {"WEIGHTS_DIR": str(self.weights)} if self.weights else {}
            session = WarmSession(folder, str(self.interpreter), request["target"], request.get("option", ""), env)
            self.sessions[request["campaign"]] = session
            self.own([folder / "tmp", home])
        number = len(list(session.runs.glob("*"))) + 1 if session.runs.exists() else 1
        run = session.runs / str(number)
        after = latest(home)
        copies = {name: sync(Path(request[name]), home.parent / name, after)
                  for name in ("code", "best") if request.get(name)}
        out = run / "out"
        out.mkdir(parents=True)
        self.own([run, out])
        done = session.run({"code": str(copies["code"]), "script": request["script"], "arguments": request["arguments"],
                            "stdout": str(run / "stdout"), "stderr": str(run / "stderr"),
                            "variables": {"SCRATCH_OUT": str(out), "BEST_CODE": str(copies.get("best", ""))}},
                           request["seconds"])
        for name in ("stdout", "stderr"):
            (run / name).touch()
        result = scratch.collect(done["exit_code"], done["timed_out"], done["seconds"], run / "stdout",
                                 run / "stderr", out)
        for path in (out, run / "stdout", run / "stderr"):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        return result | {"warm": {key: done[key] for key in ("new", "restored", "dropped", "ended")}}

    def own(self, folders: list[Path]) -> None:
        """As root, makes the user of the scripts the owner of ``folders``."""
        if machine_root():
            for folder in folders:
                scratch.own(folder, SCRATCH_USER)

    def set_aside(self) -> None:
        """Frees the GPU memory of the warm sessions before another run on the GPUs. On a CPU they stay."""
        if self.weights is None:
            return
        for session in self.sessions.values():
            session.set_aside()

    def close(self) -> None:
        """Ends the warm sessions and removes their folders."""
        for campaign in list(self.sessions):
            self.drop_session(campaign)

    def drop_session(self, campaign: str) -> None:
        if session := self.sessions.pop(campaign, None):
            session.stop()
            shutil.rmtree(session.folder, ignore_errors=True)

    def drop_scratch(self, campaign: str) -> None:
        """Ends the warm session of a campaign that has ended, and removes the home folder of its scripts."""
        self.drop_session(campaign)
        shutil.rmtree(self.home(campaign).parent, ignore_errors=True)


def tar_bytes(folder: Path, keep=lambda path: True) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and keep(path):
                tar.add(path, arcname=str(path.relative_to(folder)))
    return buffer.getvalue()


def harness_tar(target: str) -> bytes:
    """The harness, the adapter of one target and the code that targets share (`targets/shared/`). The target's
    starting code is not part of it."""
    code = TARGETS / target / "code"
    wanted = (ROOT / "harness", TARGETS / target, TARGETS / "shared")
    return tar_bytes(ROOT, lambda path: any(root in path.parents for root in wanted) and code not in path.parents
                     or path == TARGETS / "__init__.py")


class ModalRunner:
    warm = False  # each script has a sandbox of its own
    shared = False  # so does each GPU run

    def __init__(self, target: str, store: str, gpu: str | None = None, timeout_s: int = 1800):
        self.target, self.store, self.timeout_s = target, store, timeout_s
        self.gpu = gpu or runtime(target)["gpu"]
        self.practiced = set()  # the practice volumes that this runner has found complete

    @property
    def price(self) -> float:
        return dollars_per_second(self.gpu)

    def image(self):
        return gpu_image(self.target)

    def download_weights(self, option: str = "") -> None:
        """Puts the weight files of the target on the weights volume. It runs on a CPU.

        The ``weights`` of the runtime name the repository, the file patterns, the folder on the volume and,
        optionally, the ``revision``: a commit, so that the originals belong to fixed weights. ``HF_TOKEN`` is passed
        when it is set, for a gated repository. The target's options can ask for other files (``Target.weights``)."""
        import modal

        weights = load_target(self.target, option).weights(runtime(self.target)["weights"])
        token = {"HF_TOKEN": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}
        volume = modal.Volume.from_name(modal_name(WEIGHTS_VOLUME), create_if_missing=True)
        sandbox = modal.Sandbox.create(app=modal_app(), image=self.image(), timeout=3600, volumes={"/weights": volume},
                                       secrets=[modal.Secret.from_dict(token)] if token else [])
        try:
            process = sandbox.exec("bash", "-c", 'python -c "$0" "$@" 2>&1 | tail -5 && sync /weights && du -sh "$3"',
                                   DOWNLOAD, weights["repo"], json.dumps(weights["files"]),
                                   f"/weights/{weights['folder']}", weights.get("revision", ""))
            print("".join(process.stdout))
            process.wait()
            made = sandbox.exec("find", f"/weights/{weights['folder']}", "-type", "f", "-printf",
                                "%P %s\n").stdout.read()
        finally:
            sandbox.terminate()
        # The weights volume is of Modal's first version, which commits what a sandbox wrote after the sandbox ends.
        wanted = {f"{weights['folder']}/{line.rsplit(' ', 1)[0]}": int(line.rsplit(" ", 1)[1])
                  for line in made.splitlines()}
        for _ in range(90):
            shown = {entry.path: entry.size for entry in volume.listdir(weights["folder"], recursive=True)}
            if not (missing := [path for path, size in wanted.items() if shown.get(path) != size]):
                return
            time.sleep(10)
        raise HarnessError(f"after 15 minutes the weights volume still lacks {len(missing)} files, such as "
                           f"{missing[0]}")

    def python(self, script: str, files: dict[str, str], *arguments: str, timeout_s: int = 900,
               gpu: bool = False) -> str:
        """Runs a Python script on a CPU, or on the runner's GPU with ``gpu``, in the target's image with the
        weights. Returns what the script printed. The cost of a GPU is not recorded.

        ``files`` are written to /job/ first, so that their text is in no log. A name may hold folders. In
        ``arguments``, ``{weights}`` and ``{job}`` stand for the folders of the weights and of the files.
        """
        import modal

        on_gpu = {"gpu": self.gpu, "cpu": runtime(self.target).get("cpu")} if gpu else {}
        sandbox = modal.Sandbox.create(
            app=modal_app(), image=self.image(), timeout=timeout_s,
            volumes={"/weights": modal.Volume.from_name(modal_name(WEIGHTS_VOLUME)).read_only()}, **on_gpu)
        try:
            sandbox.filesystem.make_directory("/job")
            for name, text in ({"script.py": script} | files).items():
                sandbox.filesystem.write_text(text, f"/job/{name}")
            process = sandbox.exec("python", "/job/script.py", *filled(arguments, "/weights", "/job"))
            printed = process.stdout.read()
            if process.wait():
                raise RuntimeError(process.stderr.read()[-LOG_TAIL:])
            return printed
        finally:
            sandbox.terminate()

    def run(self, jobs: list[dict], turn: machine.Turn = machine.Turn()) -> Run:
        """Runs the jobs in one sandbox. The sandbox ends when the jobs end, also when this machine is offline. It
        waits for no other run, so ``turn`` has no use."""
        import modal

        folders = sorted({folder for job in jobs for folder in job["arms"].values()})
        remote = {folder: f"/job/code/{index}" for index, folder in enumerate(folders)}
        jobs = [job | {"store": self.store, "arms": {name: remote[folder] for name, folder in job["arms"].items()}}
                for job in jobs]
        steps = ["mkdir -p /job/code /job/harness", "until [ -f /job/ready ]; do sleep 0.5; done",
                 "tar -xf /job/harness.tar -C /job/harness"]
        steps += [f"mkdir -p {path} && tar -xf {path}.tar -C {path}" for path in remote.values()]
        steps += ["cd /job/harness", "python -m harness.gpu.evaluate /job/jobs.json 2>&1"]
        app = modal_app()
        secret = modal.Secret.from_dict({key: os.environ[key] for key in AWS_KEYS})
        volume = modal.Volume.from_name(modal_name(WEIGHTS_VOLUME)).read_only()
        start = time.time()
        # Without a CPU request, Modal promises a sandbox an eighth of a core, and loading and the harness's own work
        # slow down when the host is busy.
        sandbox = modal.Sandbox.create("bash", "-c", " && ".join(steps), app=app, image=self.image(), gpu=self.gpu,
                                       cpu=runtime(self.target).get("cpu"),
                                       volumes={"/weights": volume}, secrets=[secret], timeout=self.timeout_s,
                                       env={"WEIGHTS_DIR": "/weights"})
        log = ""
        try:
            files = sandbox.filesystem
            files.make_directory("/job/code")
            files.write_bytes(harness_tar(self.target), "/job/harness.tar")
            for folder, path in remote.items():
                files.write_bytes(tar_bytes(Path(folder)), f"{path}.tar")
            files.write_text(json.dumps(jobs), "/job/jobs.json")
            files.write_text("", "/job/ready")
            # The limit of the sandbox counts from its start, which can come long after it was asked for.
            while time.time() - start < self.timeout_s + 1800:
                try:  # a lost connection is not the end of the run: the results go to the store
                    if (code := sandbox.poll()) is not None:
                        log = sandbox.stdout.read()
                        if code == 124:  # Modal's exit code for a sandbox that it stopped at its limit
                            log += f"\nthe sandbox reached its time limit of {self.timeout_s} s and was stopped"
                        break
                except Exception as error:
                    log = f"lost the connection to the sandbox: {error!r}"
                time.sleep(5)
            else:
                log += f"\nthe harness stopped the sandbox after waiting {time.time() - start:.0f} s for its end"
        finally:
            seconds = time.time() - start
            run = Run(self.gpu, seconds, seconds * self.price, log)
            for attempt in range(5):  # the cost is recorded also when the network is down for a moment
                try:
                    record_spend(open_store(self.store), run.gpu, run.seconds, run.dollars,
                                 [job["out"] for job in jobs])
                    break
                except Exception as error:
                    print(f"could not record ${run.dollars:.2f} of spend, try {attempt + 1}: {error!r}")
                    time.sleep(10)
            try:
                sandbox.terminate()
            except Exception as error:
                print(f"could not stop sandbox {sandbox.object_id}: {error!r}. It stops on its own when the jobs end.")
        return run

    # The agent's scripts. Each runs in a sandbox of its own, which ends when the script ends: the agent works for
    # minutes between scripts, and a sandbox kept for the next script would be paid for that time.

    def scratch(self, request: dict, turn: machine.Turn = machine.Turn()) -> tuple[dict, Run]:
        """The whole life of the sandbox is paid. A failure of the sandbox is a result with ``harness_error``.
        ``turn`` has no use, as in ``run``."""
        start, box = time.time(), None
        try:
            volume = self.practice(request["originals"]) if request.get("originals") else None
            start = time.time()  # filling the practice volume uses no GPU
            box = self.open_box(request["campaign"], volume)
            result = self.run_in_box(box, request | ({"practice": "/practice"} if volume else {}))
        except Exception as error:
            result = {"harness_error": repr(error)}
        finally:
            if box is not None:
                try:
                    box.terminate()
                except Exception as error:
                    print(f"could not stop sandbox {box.object_id}: {error!r}. It stops on its own when idle.")
        seconds = time.time() - start
        return result, Run(self.gpu, seconds, seconds * self.price, "")

    def drop_scratch(self, campaign: str) -> None:
        """Removes the volume of the scratch runs of a campaign that has ended."""
        import modal

        modal.Volume.objects.delete(scratch_volume(campaign), allow_missing=True)

    def practice(self, originals: str):
        """The volume with the practice part of ``originals``, filled first when it is not complete. None when the
        store has no practice originals under that prefix."""
        import modal

        volume = modal.Volume.from_name(practice_volume(originals), create_if_missing=True, version=2)
        if originals in self.practiced:
            return volume
        wanted = practice.keys(open_store(self.store), self.target, originals)
        if not wanted:
            return None
        try:
            held = json.loads(b"".join(volume.read_file(PRACTICE_KEYS)))
        except FileNotFoundError:  # a volume that fill_practice has not filled
            held = None
        if held != wanted:
            self.fill_practice(volume, originals, wanted)
        self.practiced.add(originals)
        return volume

    def fill_practice(self, volume, originals: str, wanted: list[str]) -> None:
        """Copies the practice keys from the store to the volume, in a CPU sandbox with the store's keys. The
        scratch sandbox, which runs the agent's script, never gets them."""
        import modal

        command = (f"mkdir -p /job/harness && tar -xf /job/harness.tar -C /job/harness && cd /job/harness && "
                   f"python -m harness.practice {shlex.quote(self.store)} {self.target} {shlex.quote(originals)} "
                   f"/practice && cp /job/{PRACTICE_KEYS} /practice/{PRACTICE_KEYS} && sync /practice")
        secret = modal.Secret.from_dict({key: os.environ[key] for key in AWS_KEYS})
        sandbox = modal.Sandbox.create(app=modal_app(), image=self.image(),
                                       timeout=1800, volumes={"/practice": volume}, secrets=[secret])
        try:
            sandbox.filesystem.make_directory("/job")
            sandbox.filesystem.write_bytes(harness_tar(self.target), "/job/harness.tar")
            sandbox.filesystem.write_text(json.dumps(wanted), f"/job/{PRACTICE_KEYS}")
            process = sandbox.exec("bash", "-c", command)
            process.stdout.read()
            if process.wait():
                raise RuntimeError(f"could not copy the practice originals: {process.stderr.read()[-ERROR_TAIL:]}")
        finally:
            sandbox.terminate()

    def open_box(self, campaign: str, volume=None):
        """A sandbox with the image and the GPU of an evaluation, the weights read-only, no secret, no network, the
        campaign's volume at ``/scratch/kept``, and the practice volume read-only at ``/practice``."""
        import modal

        kept = modal.Volume.from_name(scratch_volume(campaign), create_if_missing=True, version=2)
        volumes = {"/weights": modal.Volume.from_name(modal_name(WEIGHTS_VOLUME)).read_only(), "/scratch/kept": kept}
        volumes |= {"/practice": volume.read_only()} if volume is not None else {}
        box = modal.Sandbox.create(app=modal_app(), image=self.image(),
                                   gpu=self.gpu, cpu=runtime(self.target).get("cpu"), timeout=3600,
                                   idle_timeout=60,  # in case the harness is gone
                                   volumes=volumes, env={"WEIGHTS_DIR": "/weights"}, block_network=True)
        box.filesystem.make_directory("/scratch/run")
        box.filesystem.write_bytes(harness_tar(self.target), "/scratch/harness.tar")
        return box

    def run_in_box(self, box, request: dict) -> dict:
        path = "/scratch/run"
        folders = {name: request[name] for name in ("code", "best") if request.get(name)}
        unpack = []
        for name, folder in folders.items():
            box.filesystem.write_bytes(tar_bytes(Path(folder)), f"{path}/{name}.tar")
            unpack.append(f"rm -rf {path}/{name} && mkdir {path}/{name} && tar -xf {path}/{name}.tar -C {path}/{name}")
        remote = request | {name: f"{path}/{name}" for name in folders} | {"home": f"{KEPT}/home", "kept": KEPT}
        box.filesystem.write_text(json.dumps(remote), f"{path}/request.json")
        process = box.exec("bash", "-c", " && ".join([*unpack, RESTORE_HOME]) + " && cd /scratch/harness && "
                           f"python -m harness.gpu.scratch {path}/request.json; {SAVE_HOME}",
                           timeout=int(request["seconds"]) + 600)
        lines = process.stdout.read().strip().splitlines()
        process.wait()
        if not lines:
            raise RuntimeError(f"the script runner printed nothing: {process.stderr.read()[-ERROR_TAIL:]}")
        return json.loads(lines[-1])
