"""What ContextGraph raises on purpose.

Everything the code refuses knowingly derives from :class:`ContextGraphError`,
and its message is written for whoever asked. Whatever else escapes - a
``KeyError``, a ``ValueError`` from ``int()`` - is a defect: the edges of the
system (the HTTP layer, the loader, the commands) answer the first kind and
log the second, and they can only tell them apart by this base class.

Standard library only and Python 3.9 compatible: the thin clients import this too.
"""

from __future__ import annotations


class ContextGraphError(Exception):
    """A condition the code foresaw. The message goes to the caller as it is."""


class NotFound(ContextGraphError):
    """What the request names does not exist: a graph, node, statement, conflict, document."""


class Invalid(ContextGraphError):
    """The request cannot be carried out as given: malformed, out of range, or not possible in this state."""
