"""Discrete actions for SEMGridEnv.

Inputs are compact action ids. Outputs are axis/index moves: fine = +/-1 index,
coarse = +/-2 indices. Moves are lattice-index based rather than fixed DAC steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

FOCUS, STIG_X, STIG_Y = "Z", "X", "Y"
AXES = (FOCUS, STIG_X, STIG_Y)


class Action(IntEnum):
    """Action ids accepted by SEMGridEnv.step()."""

    STOP = 0
    FOCUS_NEG_COARSE = 1
    FOCUS_NEG_FINE = 2
    FOCUS_POS_FINE = 3
    FOCUS_POS_COARSE = 4
    STIGX_NEG_COARSE = 5
    STIGX_NEG_FINE = 6
    STIGX_POS_FINE = 7
    STIGX_POS_COARSE = 8
    STIGY_NEG_COARSE = 9
    STIGY_NEG_FINE = 10
    STIGY_POS_FINE = 11
    STIGY_POS_COARSE = 12


MOVES: dict[Action, tuple[str, int]] = {
    Action.FOCUS_NEG_COARSE: (FOCUS, -2),
    Action.FOCUS_NEG_FINE: (FOCUS, -1),
    Action.FOCUS_POS_FINE: (FOCUS, +1),
    Action.FOCUS_POS_COARSE: (FOCUS, +2),
    Action.STIGX_NEG_COARSE: (STIG_X, -2),
    Action.STIGX_NEG_FINE: (STIG_X, -1),
    Action.STIGX_POS_FINE: (STIG_X, +1),
    Action.STIGX_POS_COARSE: (STIG_X, +2),
    Action.STIGY_NEG_COARSE: (STIG_Y, -2),
    Action.STIGY_NEG_FINE: (STIG_Y, -1),
    Action.STIGY_POS_FINE: (STIG_Y, +1),
    Action.STIGY_POS_COARSE: (STIG_Y, +2),
}

NUM_ACTIONS = len(Action)


@dataclass(frozen=True)
class ActionSet:
    """An ordered, contiguous action space exposed to the policy.

    ``members[i]`` is the underlying :class:`Action` for compact policy id ``i``.
    ``STOP`` is always compact id 0.
    """

    name: str
    members: tuple[Action, ...]

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("an action set must expose at least one action")
        if self.members[0] is not Action.STOP:
            raise ValueError("STOP must be compact id 0 in every action set")
        if len(set(self.members)) != len(self.members):
            raise ValueError(f"action set {self.name!r} repeats an action")
        for member in self.members[1:]:
            if member not in MOVES:
                raise ValueError(f"{member.name} is not a movement action")

    @property
    def n_actions(self) -> int:
        return len(self.members)

    @property
    def stop_id(self) -> int:
        return 0

    def to_action(self, compact_id: int) -> Action:
        """Underlying :class:`Action` for a compact policy id."""
        return self.members[compact_id]

    def move(self, compact_id: int) -> tuple[str, int]:
        """``(axis, delta)`` for a compact movement id."""
        return MOVES[self.members[compact_id]]

    def names(self) -> dict[int, str]:
        return {i: member.name for i, member in enumerate(self.members)}

    def moves(self) -> dict[int, tuple[str, int]]:
        return {i: MOVES[m] for i, m in enumerate(self.members) if m in MOVES}


FULL_13 = ActionSet("full13", tuple(Action))

FINE_7 = ActionSet(
    "fine7",
    (
        Action.STOP,
        Action.FOCUS_NEG_FINE,
        Action.FOCUS_POS_FINE,
        Action.STIGX_NEG_FINE,
        Action.STIGX_POS_FINE,
        Action.STIGY_NEG_FINE,
        Action.STIGY_POS_FINE,
    ),
)

ACTION_SETS: dict[str, ActionSet] = {s.name: s for s in (FULL_13, FINE_7)}
DEFAULT_ACTION_SET = FULL_13.name


def get_action_set(spec: "str | ActionSet | None") -> ActionSet:
    """Resolve an action-set name (or pass through an ``ActionSet``)."""
    if spec is None:
        return ACTION_SETS[DEFAULT_ACTION_SET]
    if isinstance(spec, ActionSet):
        return spec
    try:
        return ACTION_SETS[spec]
    except KeyError:
        raise ValueError(
            f"unknown action_set {spec!r}; expected one of {sorted(ACTION_SETS)}"
        ) from None
