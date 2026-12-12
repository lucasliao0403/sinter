"""The commands of a person who runs the harness by hand. `sinter <command> -h` lists the flags of a command.

A command runs on this machine and its GPUs (`sinter setup` first), or on Modal with --modal. A command that starts a
paid Modal run says what it costs and asks first; --yes skips the question."""

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Callable, NamedTuple

from harness import calibration, cleanup, hosts, install, keys, machine, report, runtime, smoke
from harness.adapter import load_target, names, option_text, starting_code
from harness.campaign import Campaign, pending_stop, scratch
from harness.compare import Limits
from harness.config import CAMPAIGNS, ROUNDS, load_env, store_uri
from harness.errors import LOG_TAIL, entry
from harness.export import code_patches, export_branch
from harness.gpu.arm import isolation_warning, unreadable, unreadable_message
from harness.evaluation import (alternated, evaluation_job, limits, limits_file, limits_key, originals_job, ran_result,
                                read_limits, read_result, write_limits)
from harness.profiler import (kinds_table, load_profile_job, load_summary, profile_job, read_profile, read_profiles,
                              summary)
from harness.records import attempts, load_state, new_id
from harness.runners import ModalRunner, Run, Runner, StoreReader, confirm, make_runner
from harness.store import open_store
from harness.verdict import decide, hidden_report, kind_table
from harness.workload import DEFAULT, check


def folder(text: str) -> Path:
    """A folder of the command line as an absolute path: the evaluator and the arms run in other folders."""
    return Path(text).resolve()


def store_argument(text: str) -> str:
    return text if text.startswith("s3://") else str(folder(text))


def host(args) -> hosts.Host:
    """The host of the command's campaign loop: --host, or this machine for a command without it."""
    return hosts.HOSTS[getattr(args, "host", None) or "laptop"]


def on_modal(args) -> bool:
    """Whether the GPU runs of the command run on Modal: with --modal, and on a host without a GPU, such as the Modal
    CPU host, for a target that has a GPU runtime."""
    return bool(args.modal or host(args).without_gpu and args.target and runtime.exists(args.target))


def store_of(args) -> str:
    """The store of the command: --store, or the one that ``HARNESS_STORE`` names, or else the folder ``store`` in the
    machine's folder (``harness.machine``). A run on Modal, or in a Modal sandbox, needs a store that it reaches."""
    remote = on_modal(args) or host(args).sandbox
    return args.store or store_uri(None if remote else machine.default_store())


def runner(args) -> Runner:
    made = make_runner(args.target, store_of(args), args.gpu, modal=on_modal(args))
    if isinstance(made, ModalRunner):
        return made
    made.check_readable([])  # before the warning: the check of the network of its own needs its Python too
    if warning := isolation_warning(str(made.interpreter)):
        print(warning, flush=True)
    return made


def paid(args, gpu: str, caps: dict | None = None) -> None:
    """Asks before a run on Modal GPUs, and not before one on this machine."""
    if not on_modal(args):
        return
    confirm(gpu, args.yes, caps and f"caps: GPU ${caps['gpu_dollars']:.2f}, agent ${caps['agent_dollars']:.2f}, "
                           f"{caps['hours']:g} hours; the final measurement is kept within the GPU cap")


def target_option(args) -> str:
    """The options of the target that the command gives, as ``harness.adapter.option_text`` writes them."""
    return option_text(args.target, args.option or [])


def workload(args) -> str:
    """The workload that the command gives, once its practice cases are checked to be one of each of its kinds."""
    name = args.workload or DEFAULT
    check(args.target, name)
    return name


def options(args) -> dict:
    made = {"release_memory": True} if args.release_memory else {}
    if args.groups:
        made["groups"] = args.groups.split(",")
    if args.kinds:
        made["kinds"] = args.kinds.split(",")
    return made


def report_run(run, result: dict) -> None:
    print(f"ran {run.seconds:.0f} s on {run.gpu}, about ${run.dollars:.2f}")
    if "harness_error" in result:
        print(result["harness_error"])


def weights(args) -> None:
    if not on_modal(args):
        return print(f"The weights: {install.weights(args.target, target_option(args))}")
    confirm(None, args.yes)
    ModalRunner(args.target, "").download_weights(target_option(args))


def setup(args) -> None:
    if path := unreadable([], sys.executable):
        print("WARNING: a target without a GPU Python, such as the fake target of sinter smoke, runs in the harness's "
              f"own Python. {unreadable_message(path)}", flush=True)
    install.install(args.target)
    print(f"The weights: {install.weights(args.target, target_option(args))}")


def originals(args) -> None:
    run_on = runner(args)
    paid(args, run_on.gpu)
    out = keys.run("originals-runs", args.target, new_id())
    run = run_on.run([originals_job(args.target, run_on.gpu, out, target_option(args), workload(args),
                                    repeats=args.repeats, **options(args))])
    # A case that already has an original is skipped, so a second set of cases adds only its own originals.
    result = ran_result(run_on.store, out, run.log)
    report_run(run, result)
    arm = result.get("arms", {}).get("original")
    if not arm or arm["status"] != "ok":
        raise SystemExit(f"no originals: {arm['error'] if arm else 'the run failed'}\n{run.log[-LOG_TAIL:]}")
    seconds = [item["seconds"] for item in arm["runs"]]
    print(f"{len(result['cases'])} originals in {result['job']['originals']} from {arm['device']}")
    report_chains(arm.get("chains", []))
    if not seconds:
        return print("Every case had its original already. No output was made.")
    print(f"median {statistics.median(seconds):.3f} s per output, from {min(seconds):.3f} to {max(seconds):.3f}")
    print(f"largest difference between two runs of one case: mean "
          f"{max(item['diff']['mean'] for item in arm['runs']):.4g}, worst "
          f"{max(item['diff']['worst'] for item in arm['runs']):.4g}")


def report_chains(chains: list[dict]) -> None:
    """What the originals run says about the stored states: each chain of single steps must give the original."""
    if not chains:
        return
    failed = [chain for chain in chains if "error" in chain]
    differ = [chain for chain in chains if "error" not in chain and not chain["same"]]
    print(f"stored the states of the single steps of {len(chains) - len(failed)} cases")
    if failed:
        print(f"WARNING: the single steps failed on {', '.join(chain['case'] for chain in failed)}:\n"
              f"{failed[0]['error']}")
    for chain in differ:
        print(f"WARNING: the chain of single steps of {chain['case']} does not give its original output: "
              f"mean {chain['diff']['mean']:.4g}, worst {chain['diff']['worst']:.4g}")


def submit(args) -> None:
    run_on = runner(args)
    paid(args, run_on.gpu)
    out = keys.attempt(args.target, new_id())
    option, chosen = target_option(args), workload(args)
    best, allowed = args.best or starting_code(args.target), limits(args.target, run_on.gpu, option, chosen)
    checks = {"checks": {"limits": asdict(allowed)}} if allowed.steps else {}
    job = evaluation_job(args.target, run_on.gpu, out, best, args.candidate, option, chosen, **checks, **options(args))
    if args.two_arms:
        run = run_on.run([job])
        result = read_result(run_on.store, out)
    else:  # one version at a time, in turns
        result, runs = alternated(run_on.run, job, best, args.candidate, ROUNDS, run_on.store)
        run = Run(run_on.gpu, sum(made.seconds for made in runs), sum(made.dollars for made in runs),
                  "\n".join(made.log for made in runs))
    report_run(run, result)
    print(json.dumps(decide(result, allowed), indent=2))
    if result.get("arms", {}).get("candidate", {}).get("status") == "ok":
        print(kind_table(hidden_report(result, allowed)))
    print(f"raw result: {keys.result(out)}")


def calibrate(args) -> None:
    run_on, option, chosen = runner(args), target_option(args), workload(args)
    extra = calibration.from_attempts(args.attempt)
    if args.reuse:
        results = calibration.read(args.target, run_on.store, args.reuse, extra)
    else:
        paid(args, run_on.gpu)
        with scratch() as workdir:  # an arm that runs as another user must read the candidates
            results = calibration.run(args.target, run_on, Path(workdir), new_id(), args.arms_per_job,
                                      args.only and args.only.split(","), extra, option=option, workload=chosen,
                                      two_arms=args.two_arms, **options(args))
    path, key = limits_file(args.target), limits_key(run_on.gpu, option, chosen)
    known = read_limits(args.target)
    if args.write_steps and key not in known:
        raise SystemExit(f"--write-steps keeps the tight limits of {key}, and {path} has none. Use --write.")
    made = calibration.report(results, tight=Limits.of(known[key]) if args.write_steps else None,
                              floor=load_target(args.target, option).floor)
    print(calibration.table(made))
    steps = made["steps"]["limits"] if made["steps"] and made["steps"]["separable"] else None
    if args.write:
        if not (made["separable"] and made["cheats_rejected"]):
            raise SystemExit("No limits were written: the candidates do not separate.")
        write_limits(args.target, key, made["limits"] | ({"steps": steps} if steps else {}))
        print(f"wrote the limits of {key} to {path}" + ("" if steps else ", with no step limits: rule B does not "
                                                                           "separate the candidates"))
    elif args.write_steps:
        if not steps:
            raise SystemExit("No step limits were written: rule B does not separate the candidates.")
        write_limits(args.target, key, known[key] | {"steps": steps})
        print(f"wrote the step limits of {key} to {path}, and kept its tight limits")


def stored_state(args, campaign_id: str) -> dict:
    """The state of a campaign as the store holds it. It also gives the command its target and its GPU type."""
    key = keys.state(campaign_id)
    store = open_store(store_of(args))
    if not store.exists(key):
        raise SystemExit(f"The store has no campaign {campaign_id}.")
    state = load_state(store.get(key))
    args.target, args.gpu = state["target"], args.gpu or state["gpu"]
    return state


def evidence(state: dict, store) -> str:
    """The kept changes of a campaign up to its last save, with the measurement of each."""
    lines = [f"campaign {state['id']}: {state['sessions']} sessions, {state['kept']} kept, "
             f"GPU ${state['gpu_dollars']:.2f}, agent ${state['agent_dollars']:.2f}"]
    for record in sorted(attempts(store, state["target"]), key=lambda record: record["created"]):
        if record["campaign"] == state["id"] and record["verdict"] == "kept" and report.saved(state, None, record):
            speed = record["decision"]["speed"]
            lines.append(f"- {record['commit'][:8]} {record['hypothesis']}: {speed['improvement']:.1%} faster, "
                         f"attempt {record['id']}")
    if state["final"]:
        speed = state["final"]["decision"]["speed"]
        lines.append(f"final best against the starting code: {speed['improvement']:.1%} faster on average over "
                     f"the kinds, verdict {state['final']['decision']['verdict']}")
        lines.append(kind_table(speed.get("kinds", [])))
    return "\n".join(lines)


def status(args) -> None:
    state = stored_state(args, args.campaign)
    store, caps = open_store(store_of(args)), state["caps"]
    mine = [record for record in attempts(store, state["target"]) if record["campaign"] == state["id"]]
    newer = [record for record in mine if not report.saved(state, None, record)]
    count = lambda records: report.named(Counter(record["verdict"] for record in records), report.VERDICTS)
    counts = count([record for record in mine if record not in newer])
    if newer:  # the session in progress, which the saved state does not count yet
        counts += f"; after the last save: {count(newer)}"
    print(f"{'stopped: ' + state['stopped'] if state['stopped'] else 'not stopped'}; saved {state['saved']}")
    if pending_stop(store, state):
        print("A stop is requested: the session in progress ends, then the final measurement runs.")
    if hosts.of(state).sandbox:
        sandbox = hosts.find(state["id"])
        code = sandbox and sandbox.poll()
        print("sandbox: " + ("none" if sandbox is None else "running" if code is None else f"ended with code {code}"))
        if not state["stopped"] and (sandbox is None or code is not None):
            print("The campaign is not running and has no stop reason. Continue it with: "
                  f"sinter campaign --host {state['host']} --resume {state['id']}")
    print(f"attempts: {counts}; evaluations in a row with no kept change: {state['streak']} of "
          f"{caps['max_failures_in_a_row']}")
    print("; ".join(report.long_summary(state)))
    print(f"caps: GPU ${caps['gpu_dollars']:.2f}, agent ${caps['agent_dollars']:.2f}, {caps['hours']:g} hours "
          f"({state['seconds'] / 3600:.1f} used)")
    if state.get("scratch_runs"):
        print(f"scratch runs: {state['scratch_runs']}, ${state['scratch_dollars']:.2f} of the GPU cost")
    print(evidence(state, store))


def report_command(args) -> None:
    state = stored_state(args, args.campaign)
    store = open_store(store_of(args))
    other = stored_state(args, args.compare) if args.compare else None
    print(report.text(report.load(store, state["id"]), other))


def smoke_command(args) -> None:
    if host(args).sandbox:
        confirm(None, args.yes, "the loop and the agent run in it")
    ok, text = smoke.run(args.host, args.store, args.model, projects=args.projects)
    print(text)
    raise SystemExit(0 if ok else 1)


def stop(args) -> None:
    if args.finish:
        return request_stop(args)
    print("The sandbox is stopped." if hosts.stop(args.campaign) else "No sandbox of this campaign is running.")
    print(f"Continue the campaign with: sinter campaign --host modal-cpu --resume {args.campaign}")


def request_stop(args) -> None:
    """Leaves a stop request in the store, where the campaign loop reads it, on this machine or in a sandbox."""
    state = stored_state(args, args.campaign)
    if hosts.of(state).sandbox and ((sandbox := hosts.find(state["id"])) is None or sandbox.poll() is not None):
        raise SystemExit("No sandbox of this campaign is running, so no loop would read the request. Continue it with "
                         f"a GPU cap below its spend to get the final measurement: sinter campaign --host {state['host']} "
                         f"--resume {state['id']} --gpu-dollars <dollars>")
    request = {"id": new_id(), "created": time.time()}
    open_store(store_of(args)).put(keys.stop(state["id"]), json.dumps(request).encode())
    print("The stop is requested. Within a minute the session in progress gets the time to write its handoff, as at "
          "the time limit, then the campaign saves and runs the final measurement. A campaign that is not running "
          f"reads the request when it continues. Follow it with: sinter status --campaign {state['id']}")


def cleanup_command(args) -> None:
    found = cleanup.unneeded(cleanup.modal_volumes(), open_store(store_of(args)))
    if not found:
        return print("No Modal volume of the harness is left to delete.")
    for name, why in found.items():
        print(f"{name}: {why}")
    cleanup.ask("Delete the volumes above?", args.yes)
    cleanup.remove(list(found))
    print("The volumes are deleted.")


CAPS = ("gpu_dollars", "agent_dollars", "hours", "max_failures_in_a_row")


def given_caps(args) -> dict:
    """The caps that the command names. A campaign that continues takes them in place of its own."""
    return {name: getattr(args, name) for name in CAPS if getattr(args, name) is not None}


def continued(args, state: dict) -> dict:
    """``state``, of a campaign that continues, with the caps, the message, the model, the effort and the switches
    that the command gives in place of its own."""
    state["caps"] |= given_caps(args)
    state |= {name: getattr(args, name) for name in ("message", "model", "effort") if getattr(args, name) is not None}
    state |= {name: True for name in ("release_memory", "two_arms") if getattr(args, name)}
    return state


def new_campaign(args, parent: Path) -> Campaign:
    caps = {name: getattr(args, name) for name in CAPS}
    if caps["gpu_dollars"] is None and not on_modal(args):
        caps["gpu_dollars"] = 0.0  # the GPUs of this machine cost nothing that the harness counts
    if not args.target or None in caps.values():
        raise SystemExit("A new campaign needs --target, --agent-dollars, --hours and --max-failures-in-a-row, and "
                         "on Modal --gpu-dollars.")
    start = code_patches(args.start_from, args.target) if args.start_from else ""
    run_on = runner(args)
    paid(args, run_on.gpu, caps)
    return Campaign.create(parent / f"{args.target}-{new_id()}", args.target, run_on, caps,
                           message=args.message or "", host=args.host, start=start, option=target_option(args),
                           workload=workload(args), release_memory=args.release_memory, two_arms=args.two_arms,
                           model=args.model, effort=args.effort)


def start_on_host(args) -> None:
    """Puts the campaign in the store, and starts the host that continues it from there."""
    if args.folder:
        raise SystemExit("--folder continues a campaign on this machine. With --host, use --resume.")
    state = continued(args, stored_state(args, args.resume)) if args.resume else None  # it gives the target
    if not on_modal(args):  # with no GPU run to ask about, the sandbox is the paid run
        confirm(None, args.yes, "the campaign loop and the agent run in it")
    if args.resume:
        paid(args, args.gpu, state["caps"])
        open_store(store_of(args)).put(keys.state(state["id"]), json.dumps(state, indent=1).encode())
    else:
        with tempfile.TemporaryDirectory() as parent:
            current = new_campaign(args, Path(parent))
            current.backup()
            state = current.state
    # The person was asked here; the sandbox has no terminal. The stored state holds the rest of the command.
    passed = ["--yes", "--store", store_of(args)] + (["--modal"] if on_modal(args) else []) \
        + (["--max-sessions", str(args.max_sessions)] if args.max_sessions is not None else [])
    sandbox = host(args).start(state["id"], passed, state["caps"]["hours"], state["target"])
    print(f"campaign {state['id']} runs in the sandbox {sandbox}. This machine can go offline.")
    print(f"sinter status --campaign {state['id']}\nsinter stop --campaign {state['id']}")


def campaign(args) -> None:
    if (args.resume or args.folder) and (args.option or args.workload or args.start_from):
        raise SystemExit("A campaign keeps the options, the workload and the code it started with: --option, "
                         "--workload and --start-from go only with a new campaign.")
    if host(args).sandbox:
        return start_on_host(args)
    if args.resume:
        state = stored_state(args, args.resume)
        if (CAMPAIGNS / args.resume).exists():
            raise SystemExit(f"{CAMPAIGNS / args.resume} exists. Continue it with --folder.")
        paid(args, args.gpu, state["caps"] | given_caps(args))
        current = Campaign.restore(CAMPAIGNS / args.resume, runner(args))
    else:
        current = Campaign(args.folder, runner(args)) if args.folder else new_campaign(args, CAMPAIGNS)
        if args.folder:
            paid(args, current.runner.gpu, current.state["caps"] | given_caps(args))
    if args.folder or args.resume:
        continued(args, current.state)
        current.save()
    print(f"campaign {current.state['id']} in {current.folder}", flush=True)
    reason = current.run(args.max_sessions)
    print(f"stopped: {reason}")
    if args.max_sessions is None:
        current.finish()
        current.runner.drop_scratch(current.state["id"])  # the campaign has ended: its scratch home is not needed
    print(evidence(current.state, current.store))


def profile(args) -> None:
    run_on = runner(args)
    paid(args, run_on.gpu)
    out = keys.run("profiles", args.target, new_id())
    job = load_profile_job if args.load else profile_job
    run = run_on.run([job(args.target, run_on.gpu, out, args.candidate or starting_code(args.target),
                          target_option(args), workload(args), **options(args))])
    report_run(run, read_result(run_on.store, out))
    if args.load:
        made = read_profile(run_on.store, out, "load_profile.json")
        print(load_summary(made) if made else run.log[-LOG_TAIL:])
        print(f"every stack: {out}/load_stacks.txt")
        return
    profiles = read_profiles(open_store(run_on.store), f"{out}/profiles/best")
    if not profiles:
        print(run.log[-LOG_TAIL:])
        return
    print(kinds_table(profiles))
    for kind, made in profiles.items():
        print(f"\nKind {kind}:\n{summary(made, top=None)}")
    print(f"the profile of each kind: {out}/profiles/best/<kind>.json; the trace of the first kind: {out}/trace.json.gz")


def export(args) -> None:
    if args.campaign:
        stored_state(args, args.campaign)
        with tempfile.TemporaryDirectory() as parent:
            current = Campaign.restore(Path(parent) / args.campaign, StoreReader(store_of(args), args.gpu))
            branch = export_branch(current.state, current.workspace)
    elif args.folder:
        state = json.loads((args.folder / "state.json").read_text())
        args.target, args.gpu = state["target"], state["gpu"]
        current = Campaign(args.folder, StoreReader(store_of(args), args.gpu))
        branch = export_branch(current.state, current.workspace)
    else:
        raise SystemExit("Give --campaign or --folder.")
    print(f"branch: {branch}")
    print(evidence(current.state, current.store))


def shared_flags() -> dict:
    """The flags that several commands share, by their name in the parsed arguments: each command takes those it
    reads, and the others keep their default."""
    return {
        "target": (["--target"], {"choices": names(), "help": "the model; a command that names a campaign reads it "
                                                              "from the campaign"}),
        "gpu": (["--gpu"], {"help": "with --modal, the Modal GPU type, with a count for several, such as B200:8; the "
                                    "default is in the target's runtime.json. On this machine, the run's GPUs are "
                                    "the machine's, and --gpu only checks them"}),
        "modal": (["--modal"], {"action": "store_true",
                                "help": "run the GPU runs on Modal, a fresh sandbox for each; the default is this "
                                        "machine and its GPUs"}),
        "store": (["--store"], {"type": store_argument, "help": "where outputs go: a folder or "
                                                                "s3://<bucket>/<prefix>; the default is HARNESS_STORE"}),
        "option": (["--option"], {"action": "append", "metavar": "NAME=VALUE",
                                  "help": "an option of the target, such as layers=0-7 for a language model; "
                                          "repeatable. A run with options has originals and limits of its own. A "
                                          "campaign keeps its options"}),
        "workload": (["--workload"], {"metavar": "NAME", "help": "the workload, a file in the target's workloads/: "
                                                                 "its kinds of request and the share of each; the "
                                                                 "default is the target's default workload. A campaign "
                                                                 "keeps its workload"}),
        "kinds": (["--kinds"], {"help": "the kinds of input to run, separated by commas; the default is every kind"}),
        "groups": (["--groups"], {"help": "the case groups to run, separated by commas; the default is both"}),
        "release_memory": (["--release-memory"], {
            "action": "store_true",
            "help": "return cached GPU memory after each output, for a small GPU"}),
        "yes": (["--yes", "-y"], {"action": "store_true", "help": "start the paid Modal run without asking"}),
        "two_arms": (["--two-arms"], {
            "action": "store_true",
            "help": "load the best and the candidate side by side and time them in turns; the default loads one "
                    "version at a time, for a GPU that is too small for two. A campaign keeps it"}),
    }


RUN = ("target", "gpu", "modal", "store", "option", "workload", "kinds", "groups", "release_memory", "yes")


def originals_flags(sub) -> None:
    sub.add_argument("--repeats", type=int, default=2)


def calibrate_flags(sub) -> None:
    sub.add_argument("--arms-per-job", type=int, default=2, help="with --two-arms: the current best plus this many "
                                                                 "candidates, less one")
    sub.add_argument("--only", help="candidate names, separated by commas")
    sub.add_argument("--reuse", help="the id of an earlier calibration run: report on it and run nothing")
    sub.add_argument("--attempt", action="append", default=[], metavar="GROUP:ID",
                     help="also a stored attempt of a past campaign, as a candidate of this group; repeatable")
    sub.add_argument("--write", action="store_true", help="write the limits to the target's limits.json, with the "
                                                          "step limits when rule B separates the candidates")
    sub.add_argument("--write-steps", action="store_true", help="write only the step limits, derived against the "
                                                                "tight limits that limits.json holds, and keep those")


def profile_flags(sub) -> None:
    sub.add_argument("--candidate", type=folder, help="a folder of inference code")
    sub.add_argument("--load", action="store_true", help="profile the load of the model, and not an output")


def submit_flags(sub) -> None:
    sub.add_argument("--candidate", required=True, type=folder, help="a folder of inference code")
    sub.add_argument("--best", type=folder, help="the folder of the current best; the default is the starting code")


def campaign_flags(sub) -> None:
    sub.add_argument("--host", choices=list(hosts.HOSTS), default="laptop",
                     help="where the campaign loop and the agent run")
    sub.add_argument("--folder", type=folder, help="continue the campaign in this folder")
    sub.add_argument("--resume", metavar="ID", help="continue this campaign from the store, in a new folder")
    sub.add_argument("--start-from", metavar="BRANCH", help="a branch of this repository that export made, for "
                     "example campaign/<id>: the new campaign starts from its kept commits")
    # With --folder or --resume, a cap that is given replaces the campaign's own.
    sub.add_argument("--gpu-dollars", type=float, help="cap on the GPU cost on Modal, the final measurement included; "
                                                       "leave it out on this machine, whose GPUs cost nothing")
    sub.add_argument("--agent-dollars", type=float, help="cap on the cost of the agent, as Claude Code reports it")
    sub.add_argument("--hours", type=float, help="cap on the wall time")
    sub.add_argument("--max-failures-in-a-row", type=int,
                     help="stop after this many evaluations in a row with no kept change")
    sub.add_argument("--message", help="your own instructions to the agent, shown in every briefing; with --folder "
                                       "or --resume, it replaces the message of the campaign")
    sub.add_argument("--model", help="the model of the agent; the default is AGENT_MODEL in harness/config.py")
    sub.add_argument("--effort", help="the effort of the agent, such as medium; the default is AGENT_EFFORT in "
                                      "harness/config.py")
    sub.add_argument("--max-sessions", type=int, help="stop after this many sessions, with no final measurement")


def campaign_id_flag(sub) -> None:
    sub.add_argument("--campaign", metavar="ID", required=True)


def report_flags(sub) -> None:
    campaign_id_flag(sub)
    sub.add_argument("--compare", metavar="ID", help="a second campaign, to compare the final bests")


def smoke_flags(sub) -> None:
    sub.add_argument("--host", choices=list(hosts.HOSTS), default="laptop", help="where the loop and the agent run")
    sub.add_argument("--model", help="the model of the agent; the default is AGENT_MODEL in harness/config.py")
    sub.add_argument("--projects", action="store_true", help="a strategy session and then a step of a project that "
                                                             "ends in a checkpoint, instead of one session")


def stop_flags(sub) -> None:
    campaign_id_flag(sub)
    sub.add_argument("--finish", action="store_true", help="end the session in progress as at the time limit, save, "
                                                           "and run the final measurement")


def export_flags(sub) -> None:
    sub.add_argument("--campaign", metavar="ID", help="the campaign, read from the store")
    sub.add_argument("--folder", type=folder, help="the folder of the campaign on this machine")


def cleanup_flags(sub) -> None:
    sub.add_argument("--yes", "-y", action="store_true", help="delete without asking")


class Command(NamedTuple):
    function: Callable  # runs the command with the parsed arguments
    text: str  # the help
    shared: tuple[str, ...]  # the names of the shared flags that it takes
    flags: Callable | None = None  # adds its own flags
    target_required: bool = True  # whether --target is required, when it takes --target


COMMANDS = {
    "setup": Command(setup, "install the GPU Python of the target on this machine, from its runtime.json, and "
                            "download its weights", ("target", "option")),
    "weights": Command(weights, "download the weights of the target to this machine, or with --modal to the Modal "
                                "volume", ("target", "option", "modal", "yes")),
    "originals": Command(originals, "make the original outputs", RUN, originals_flags),
    "calibrate": Command(calibrate, "run the calibration candidates and print the allowed difference and the step "
                                    "limits", RUN + ("two_arms",), calibrate_flags),
    "profile": Command(profile, "profile the starting code, or the folder given with --candidate", RUN, profile_flags),
    "submit": Command(submit, "evaluate one candidate and print the verdict", RUN + ("two_arms",), submit_flags),
    "campaign": Command(campaign, "start a campaign of the agent, or continue one",
                        ("target", "gpu", "modal", "store", "option", "workload", "release_memory", "two_arms", "yes"),
                        campaign_flags, target_required=False),
    "status": Command(status, "the state, the attempts and the cost of a campaign", ("store",), campaign_id_flag),
    "report": Command(report_command, "what happened in a campaign: outcomes, times, costs and tests", ("store",),
                      report_flags),
    "smoke": Command(smoke_command, "one session on the fake target with the real agent: PASS or FAIL",
                     ("store", "yes"), smoke_flags),
    "stop": Command(stop, "end the sandbox of a campaign", ("store",), stop_flags),
    "export": Command(export, "put the kept commits of a campaign on a branch of this repository", ("store",),
                      export_flags),
    "cleanup": Command(cleanup_command, "delete the Modal volumes of the harness that are no longer needed: scratch "
                                        "homes of campaigns that are not running, practice originals of an earlier "
                                        "starting code", ("store",), cleanup_flags),
}


def parser() -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(prog="sinter", description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = made.add_subparsers(dest="command", required=True, metavar="COMMAND")
    shared = shared_flags()
    for name, command in COMMANDS.items():
        sub = subparsers.add_parser(name, help=command.text, description=command.text)
        sub.set_defaults(function=command.function, **{dest: None for dest in shared if dest not in command.shared})
        for dest in command.shared:
            flag_names, settings = shared[dest]
            sub.add_argument(*flag_names, **settings,
                             **({"required": command.target_required} if dest == "target" else {}))
        if command.flags:
            command.flags(sub)
    return made


@entry
def main(argv: list[str] | None = None) -> None:
    load_env()
    args = parser().parse_args(argv)
    args.function(args)

if __name__ == "__main__":
    main()
