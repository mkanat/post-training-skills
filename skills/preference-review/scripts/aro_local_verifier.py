"""A networkless Linux backend for the optional ARO adapter's private Python tests."""

import subprocess
import tempfile
from pathlib import Path


class LocalVerifier:
    """Require Linux user and network namespaces. Never fall back to a host interpreter."""

    def __init__(self):
        from aro.train.posttrain_sandbox import CHILD_RUNNER_SOURCE

        self.command = [
            "/usr/bin/bwrap",
            "--unshare-all",
            "--unshare-user",
            "--unshare-net",
            "--unshare-pid",
            "--disable-userns",
            "--new-session",
            "--die-with-parent",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--ro-bind",
            "/usr/bin/python3",
            "/usr/bin/python3",
        ]
        # Restrict mounts to the interpreter and system libraries. No project, home, proc or devices.
        for lib in ("lib64", "lib"):
            path = Path("/usr") / lib
            if path.is_dir():
                self.command.extend(
                    [
                        "--ro-bind",
                        str(path),
                        str(path),
                        "--symlink",
                        f"usr/{lib}",
                        f"/{lib}",
                    ]
                )
        self.command.extend(
            [
                "--remount-ro",
                "/",
                "/usr/bin/python3",
                "-I",
                "-S",
                "-c",
                CHILD_RUNNER_SOURCE,
                "--strict-limits",
            ]
        )

    def run(self, payload_bytes, *, timeout_s):
        from aro.train.posttrain_sandbox import MAX_STREAM_BYTES, SandboxRawResult

        # The child sets a file-size limit before executing any candidate code.
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as error:
            try:
                proc = subprocess.run(
                    self.command,
                    input=payload_bytes,
                    stdout=output,
                    stderr=error,
                    cwd="/",
                    env={},
                    timeout=timeout_s + 2,
                    check=False,
                )
                code, expired = proc.returncode, False
            except subprocess.TimeoutExpired:
                code, expired = -9, True
            except OSError as exc:
                return SandboxRawResult(
                    -1, b"", b"", infra_error=f"cannot launch Bubblewrap: {exc}"
                )
            output.seek(0)
            error.seek(0)
            return SandboxRawResult(
                code,
                output.read(MAX_STREAM_BYTES + 256),
                error.read(4096),
                timed_out=expired,
            )


def qualified_verifier():
    from aro.train.posttrain_sandbox import qualify_sandbox_backend

    backend = LocalVerifier()
    qualify_sandbox_backend(backend)
    return backend
