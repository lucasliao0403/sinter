# A GPU machine on Modal

How to run sinter in its default mode on one Modal GPU that you log into with SSH, as on any GPU machine. `harness/box.py` starts the machine: a Modal sandbox with the GPU, an SSH server, uv and Claude Code, and the weights volume of Modal mode at `/data/weights`. Modal ends a sandbox after 24 hours at most, and the GPU is paid by the second until then.

## Start

On your own computer, in a clone with a Modal token (`modal token new`) and the store's keys in `.env`:

```
.venv/bin/python -m harness.box --gpu L40S --hours 24
```

It prints the ssh command and the command that stops the machine. The key is the first `~/.ssh/*.pub`, or `--key`. `/root/sinter.env` on the machine holds the store's keys from your `.env`, the Claude login from the Modal secret `claude-code`, `HARNESS_DATA=/data` and `HARNESS_AGENT_USER=ubuntu`.

You log in as root: Modal sets the "no new privileges" flag, so sudo cannot work there. The harness runs the agent as the user `ubuntu` and the code under test as user 65532.

## Set up

```
git clone https://github.com/lucasliao0403/sinter /sinter && cd /sinter && uv sync
cp /root/sinter.env .env && chmod 600 .env
tmux new -s sinter
.venv/bin/sinter setup --target flux3_klein
```

`sinter setup` builds the GPU Python under `/data/python` and finds the weights on the volume. The store is the S3 store of `.env`, so the campaign and its results outlive the machine.

## A campaign

```
git fetch origin campaign/<id>:campaign/<id>     # the campaign to start from
.venv/bin/python -m targets.flux3_klein.make_cases --workload batched
.venv/bin/sinter originals --target flux3_klein --workload batched
.venv/bin/sinter calibrate --target flux3_klein --workload batched --write
.venv/bin/sinter campaign --target flux3_klein --workload batched --start-from campaign/<id> \
  --hours 20 --agent-dollars 250 --max-failures-in-a-row 15
```

`make_cases` is needed only when the store has no hidden cases of the workload. `calibrate --write` changes `limits.json` in this clone. `sinter status --campaign <id>` and `sinter report --campaign <id>` show the campaign from any machine with the store's keys.

## When the machine ends

The store keeps the campaign after every session. On a new machine, set up as above, then run `calibrate --write` again or copy `limits.json`, and continue with `sinter campaign --resume <id>`. At the end, `sinter export --campaign <id>` puts the kept commits on a branch; push it from a clone with GitHub access.

Stop the machine with `python -m harness.box --stop <sandbox id>`.
