"""Exceptions shared by the LLM client and the agent loop."""


class ContextOverflow(Exception):
    """The conversation no longer fits in the model's context window.

    This is a property of the episode, not a transient server error: the episode is closed
    with finish="context" and recorded, instead of being retried forever on resume."""
