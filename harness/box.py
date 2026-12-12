"""A GPU machine on Modal that you log into with SSH, to run sinter in its default mode as on any GPU machine.

  python -m harness.box [--gpu L40S] [--hours 24] [--key ~/.ssh/id_ed25519.pub]
  python -m harness.box --stop <sandbox id>

It starts one Modal sandbox with the GPU and prints the ssh command. You log in as root: Modal sets the "no new
privileges" flag, so sudo cannot work there. The agent runs as the user ``ubuntu`` (``HARNESS_AGENT_USER``). The
image has uv, Claude Code and ``cuda-checkpoint``, which keeps a warm session warm through a test. The weights volume
of Modal mode is at ``/data/weights``, so ``sinter setup`` finds the weights there (``HARNESS_DATA=/data``).
``/root/sinter.env`` holds the store's keys, ``HARNESS_STORE`` and the Claude login of this machine's environment and
of the Modal secret: copy it to ``.env`` in the clone. ``docs/modal-box.md`` has the steps. Modal ends a sandbox after
24 hours; the store keeps the campaign, and ``sinter campaign --resume`` continues it on a new box. The GPU is paid by
the second until the sandbox ends.
"""

import argparse
import os
from pathlib import Path

from harness.config import AWS_KEYS, MODAL_PREFIX, WEIGHTS_VOLUME, modal_name
from harness.errors import entry
from harness.hosts import CLAUDE_CODE, LOGIN_SECRET, MAX_SANDBOX_S
from harness.runners import modal_app

PACKAGES = ("openssh-server", "sudo", "git", "curl", "tmux", "bubblewrap", "socat", "ca-certificates", "build-essential",
            "nodejs", "npm")
# Moves a warm session's GPU state to host memory while another GPU run has the GPU (harness/gpu/snapshot.py).
# CRIU is left out: Modal's sandbox lacks the capabilities that it needs (issue 162).
CUDA_CHECKPOINT = "https://raw.githubusercontent.com/NVIDIA/cuda-checkpoint/main/bin/x86_64_Linux/cuda-checkpoint"
PASSED = (*AWS_KEYS, "HARNESS_STORE", "BENCH_S3_BUCKET", MODAL_PREFIX)  # written to ~/sinter.env on the box
USER = "ubuntu"  # the agent's user

START = f"""set -e
mkdir -p /root/.ssh /run/sshd /data
printf '%s\\n' "$BOX_KEY" > /root/.ssh/authorized_keys
for name in {' '.join(PASSED)} CLAUDE_CODE_OAUTH_TOKEN; do
  [ -n "${{!name}}" ] && printf '%s=%s\\n' "$name" "${{!name}}"
done > /root/sinter.env
printf 'HARNESS_DATA=/data\\nHARNESS_AGENT_USER={USER}\\n' >> /root/sinter.env
chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys /root/sinter.env
ssh-keygen -A
exec /usr/sbin/sshd -D -e -o PasswordAuthentication=no
"""


def image():
    import modal

    return (modal.Image.debian_slim(python_version="3.12").apt_install(*PACKAGES)
            .pip_install("uv")
            .run_commands(f"npm install -g @anthropic-ai/claude-code@{CLAUDE_CODE}",
                          f"useradd --create-home --shell /bin/bash {USER}",
                          f"curl -fsSL -o /usr/local/bin/cuda-checkpoint {CUDA_CHECKPOINT}",
                          "chmod +x /usr/local/bin/cuda-checkpoint"))


def start(gpu: str, hours: float, key: str):
    import modal

    secrets = [modal.Secret.from_dict({"BOX_KEY": key} | {name: os.environ[name] for name in PASSED
                                                             if os.environ.get(name)})]
    try:
        secrets.append(modal.Secret.from_name(modal_name(LOGIN_SECRET)))
    except modal.exception.NotFoundError:
        print("No Claude login secret on Modal: log in with `claude` on the box.")
    sandbox = modal.Sandbox.create(
        "bash", "-c", START, app=modal_app(), image=image(), gpu=gpu, cpu=8, memory=64 * 1024,
        timeout=int(min(MAX_SANDBOX_S, hours * 3600)), unencrypted_ports=[22], secrets=secrets,
        volumes={"/data/weights": modal.Volume.from_name(modal_name(WEIGHTS_VOLUME))})
    tunnel = sandbox.tunnels(timeout=120)[22]
    host, port = tunnel.unencrypted_host, tunnel.unencrypted_port
    print(f"sandbox {sandbox.object_id}, {gpu}, ends in {min(hours, MAX_SANDBOX_S / 3600):g} h at the latest")
    print(f"ssh -p {port} root@{host}")
    print(f"stop it: python -m harness.box --stop {sandbox.object_id}")
    return sandbox


def stop(sandbox_id: str) -> None:
    import modal

    modal.Sandbox.from_id(sandbox_id).terminate()
    print(f"stopped {sandbox_id}")


@entry
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu", default="L40S")
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--key", type=Path, help="your public SSH key; the default is the first ~/.ssh/*.pub")
    parser.add_argument("--stop", metavar="SANDBOX_ID", help="end a box")
    args = parser.parse_args(argv)
    if args.stop:
        return stop(args.stop)
    key = args.key or next(iter(sorted(Path.home().glob(".ssh/*.pub"))), None)
    if key is None:
        raise SystemExit("No public key: make one with ssh-keygen, or pass --key.")
    start(args.gpu, args.hours, key.read_text().strip())


if __name__ == "__main__":
    main()
