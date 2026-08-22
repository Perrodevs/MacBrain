from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
import threading
import uuid


class OperationCancelled(RuntimeError):
    pass


@dataclass
class CancellationToken:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    _event: threading.Event = field(default_factory=threading.Event, repr=False)

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise OperationCancelled("Operación cancelada por el usuario.")


_CURRENT_TOKEN: ContextVar[CancellationToken | None] = ContextVar(
    "macbrain_cancellation_token", default=None
)


def bind_cancellation_token(token: CancellationToken | None) -> Token:
    return _CURRENT_TOKEN.set(token)


def reset_cancellation_token(binding: Token) -> None:
    _CURRENT_TOKEN.reset(binding)


def current_cancellation_token() -> CancellationToken | None:
    return _CURRENT_TOKEN.get()


def check_cancelled() -> None:
    token = current_cancellation_token()
    if token is not None:
        token.raise_if_cancelled()
