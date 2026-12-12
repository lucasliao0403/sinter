# Where it runs, and the store

## Where a campaign runs

`--host` sets where the campaign loop and the agent run, and `--modal` where the GPU runs go. A later host is one more `Host` in `HOSTS` of `harness/hosts.py`.

| `--host` | Campaign loop and agent | Evaluations and scratch runs |
| --- | --- | --- |
| `laptop` (default) | This machine. It must stay awake and online. | This machine and all its GPUs, one run at a time; with `--modal`, a fresh Modal GPU sandbox for each |
| `modal-cpu` | One Modal CPU sandbox, with the image of the target's GPU box and no GPU. The command starts it and returns, and the sandbox ends when the campaign ends. | A fresh Modal GPU sandbox for each, started from the CPU sandbox |

## A GPU machine

On a machine with NVIDIA GPUs, everything runs on the machine: `sinter setup --target <name>` installs the target's GPU Python and downloads its weights, and then every command runs the target there. The machine's folder, `/var/tmp/sinter` or the one that `HARNESS_DATA` names, holds:

- `python/<target>-<hash>`: the GPU Python of a target, a new one for each version of its `runtime.json`, with the CUDA toolkit of the kernel tools in its `cuda` folder, and `python/interpreters`, the Python that uv installed for it.
- `weights/<folder>`: the weights, as on the Modal volume.
- `store`: the store, when `--store` and `HARNESS_STORE` name none. It is readable by its owner only.
- `scratch/<campaign id>`: the scratch runs of a campaign: their home folder `home`, with their compile caches, and the code that they run from, `code` and `best`. The campaign removes it when it ends.
- `arms/<n>`: the fixed folder of the n-th arm of an evaluation, with its code and its home folder, which the next evaluation replaces; `arms.lock` is held while an evaluation uses them.
- `gpu.lock`: a GPU run holds it while it runs, so that no run times while another uses the GPUs. A test or a scratch run of the agent waits for it.

Each run gets a copy of the harness and of the code of its arms in a temporary folder, so the repository can be in a home folder. A target without a GPU Python, such as the fake target, runs in the harness's own Python, which user 65532, the user of the code under test, must reach: on Ubuntu, whose home folders let no other user in, `chmod o+x ~`. Run the commands with sudo: the code under test then runs as user 65532, in a network of its own, and the agent as the user that ran sudo (see [Security](security.md)).

## What a campaign saves

After every session a campaign saves its state, its commits and the logs of its sessions to the store, under `campaigns/<id>/`. For each session `sessions/<n>.json` holds Claude Code's result objects, one for each run of the session, and `sessions/<n>.transcript.jsonl` holds the whole stream of the session: what the agent wrote, its tool calls and their results. The transcript holds only what the agent saw, so nothing about a hidden case. Modal ends a sandbox after 24 hours at most, and `--resume` continues the campaign from the last saved session.

## The agent's workspace

The agent works in the `workspace/` folder of the campaign. Its briefing is also the file `.harness/briefing.md` there, so the agent can read it again, for example after Claude Code has compacted the session. The agent reads the web with its search and fetch tools, and its shell runs in the Claude Code sandbox: it reads and writes only the workspace and reaches only the hosts in `SHELL_DOMAINS` in `harness/agent.py`. The code under test runs without the harness's keys and as an unprivileged user. On Modal it cannot reach the network, in a test or a scratch run; on this machine as root, a test's code and a script cannot either, where the machine allows a network of its own.

- On this machine, a campaign folder is in `/var/tmp/inference-campaigns/` on Linux and `/Users/Shared/inference-campaigns/` on macOS, or in the folder that `HARNESS_CAMPAIGNS` names.
- As root, the harness runs the code under test as user 65532, so the target's GPU Python must be in a folder that every user can read, as the machine's folder is.
- The CPU sandbox runs the image of the target's GPU box, without the GPU, so the agent reads the source of its packages and runs its `python`, `nvcc` and `g++` there. The harness runs in a Python of its own, in `/opt/harness-python`, so its packages change none of the image. A target with no GPU box, such as the fake target, gets a plain Python image.
- In the CPU sandbox, the harness runs as root and holds the keys. The agent runs as the user `agent`, which owns only the workspace: it cannot write the harness's files or read the harness's environment. Its Claude Code login is the Modal secret `claude-code`. Make it with `claude setup-token`, then `modal secret create claude-code CLAUDE_CODE_OAUTH_TOKEN=<the token>`.

## Modal and the store

- The harness reads its keys from `.env` on this machine, which git ignores. [`.env.example`](../.env.example) lists them.
- On Modal the harness uses the app `inference-testing` and the volume `hf-cache`, which keeps the weights between runs; it makes both when they are missing, and uses a volume of that name that the account already has. `--host modal-cpu` also needs the secret `claude-code` (see above).
- `HARNESS_MODAL_PREFIX` puts a prefix before the name of the app, of each volume and of the secret: with `HARNESS_MODAL_PREFIX=me-`, the app `me-inference-testing`, the volume `me-hf-cache` and the secret `me-claude-code`. Set it when the account already uses one of these names for something else.
- A campaign keeps its scratch home on the volume `scratch-<id>` and removes it when it ends; the practice originals are on a volume `practice-<target>-<gpu>-<hash>` for each starting code. `sinter cleanup` deletes those that are left behind.
- The store is the folder or `s3://<bucket>/<prefix>` that `--store` or `HARNESS_STORE` names; a relative folder is relative to the folder that the command runs in. With neither, a run on this machine uses the machine's folder, and a run on Modal stops: it needs a store on S3. It holds the hidden cases, the original outputs, every attempt, every paid run and every campaign.
