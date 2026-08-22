from __future__ import annotations

from dataclasses import dataclass
import os
import signal
import subprocess
import time
from typing import Sequence

from macbrain.cancellation import OperationCancelled, current_cancellation_token
from macbrain.safety import clamp_text


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def run_command(
    command: Sequence[str],
    *,
    cwd: str | None = None,
    timeout: int = 20,
    max_output_chars: int = 12000,
) -> CommandResult:
    try:
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=None,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        return CommandResult(127, "", str(exc))
    except PermissionError as exc:
        return CommandResult(126, "", str(exc))
    except OSError as exc:
        return CommandResult(126, "", str(exc))
    started = time.monotonic()
    try:
        while True:
            token = current_cancellation_token()
            if token is not None and token.cancelled:
                _terminate_process(process)
                raise OperationCancelled("Comando cancelado por el usuario.")
            try:
                stdout, stderr = process.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() - started >= timeout:
                    _terminate_process(process)
                    stdout, stderr = process.communicate()
                    return CommandResult(
                        124,
                        clamp_text((stdout or "").strip(), max_output_chars),
                        clamp_text(
                            ((stderr or "").strip() + f"\nTiempo agotado después de {timeout}s.").strip(),
                            max_output_chars,
                        ),
                    )
    except BaseException:
        if process.poll() is None:
            _terminate_process(process)
        raise

    return CommandResult(
        process.returncode,
        clamp_text((stdout or "").strip(), max_output_chars),
        clamp_text((stderr or "").strip(), max_output_chars),
    )


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        process.terminate()
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            process.kill()
