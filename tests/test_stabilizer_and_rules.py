"""Tests for GestureStabilizer and RuleEngine (lock, confirm, cancel, slot selection)."""

from __future__ import annotations

from hand_smart.config import RulesConfig
from hand_smart.gestures import GestureStabilizer
from hand_smart.rules import RuleEngine, SmartAction


def test_stabilizer_vote_hold_lock_and_release():
    stab = GestureStabilizer(vote_window=3, hold_duration=0.80, release_duration=0.35)

    # Frame 1-2: AC_ON starts holding
    s1 = stab.update("AC_ON", now=0.0)
    assert s1.triggered_action is None
    assert s1.hold_progress == 0.0

    # Brief glitch frame shouldn't break majority
    s2 = stab.update("AC_ON", now=0.3)
    assert s2.triggered_action is None
    assert 0.3 < s2.hold_progress < 0.5

    # Reaches 0.8s -> triggers once
    s3 = stab.update("AC_ON", now=0.85)
    assert s3.triggered_action == "AC_ON"
    assert s3.is_locked is True

    # Holding continuously does not re-trigger
    s4 = stab.update("AC_ON", now=1.50)
    assert s4.triggered_action is None
    assert s4.is_locked is True

    # Release for < 0.35s keeps lock (vote_window=3 flips to NO_ACTION on 2nd NO_ACTION at 1.70)
    stab.update("NO_ACTION", now=1.60)
    stab.update("NO_ACTION", now=1.70)
    assert stab.locked_action == "AC_ON"

    # Release >= 0.35s after 1.70 unlocks
    stab.update("NO_ACTION", now=2.06)
    assert stab.locked_action is None

    # Can trigger AC_ON again (2nd AC_ON at 2.95 wins majority and starts hold timer)
    stab.update("AC_ON", now=2.10)
    stab.update("AC_ON", now=2.95)
    s_again = stab.update("AC_ON", now=3.80)
    assert s_again.triggered_action == "AC_ON"


def test_rule_engine_lock_confirmation_and_slots():
    cfg = RulesConfig(
        pipelines={
            "detect": {
                "like": "AC_ON",
                "dislike": "AC_OFF",
                "timeout": "SYSTEM_TOGGLE_LOCK",
                "ok": "SYSTEM_CONFIRM",
                "stop": "SYSTEM_CANCEL",
                "xsign": "SCENE_ALL_OFF",
                "two": "SELECT_SLOT_2",
                "peace": "SELECT_SLOT_2",
            }
        }
    )
    engine = RuleEngine(cfg, slot_timeout_sec=10.0, confirm_timeout_sec=6.0)

    # Lock via timeout
    d_lock = engine.evaluate_trigger(SmartAction.SYSTEM_TOGGLE_LOCK.value, now=1.0)
    assert engine.gesture_locked is True
    assert d_lock.execute_actions == []

    # Normal action blocked while locked
    d_blocked = engine.evaluate_trigger(SmartAction.AC_ON.value, now=2.0)
    assert d_blocked.execute_actions == []

    # Unlock via timeout
    engine.evaluate_trigger(SmartAction.SYSTEM_TOGGLE_LOCK.value, now=3.0)
    assert engine.gesture_locked is False

    # Sensitive action requires confirmation
    d_pending = engine.evaluate_trigger(SmartAction.SCENE_ALL_OFF.value, now=4.0)
    assert d_pending.execute_actions == []
    assert engine.pending_confirmation_action == SmartAction.SCENE_ALL_OFF.value

    # Cancel clears confirmation
    engine.evaluate_trigger(SmartAction.SYSTEM_CANCEL.value, now=4.5)
    assert engine.pending_confirmation_action is None

    # Confirm executes pending action
    engine.evaluate_trigger(SmartAction.SCENE_ALL_OFF.value, now=5.0)
    d_confirm = engine.evaluate_trigger(SmartAction.SYSTEM_CONFIRM.value, now=6.0)
    assert d_confirm.execute_actions == [SmartAction.SCENE_ALL_OFF.value]

    # Slot 2 (Light) retargets 'like' -> LIGHT_ON
    engine.evaluate_trigger(SmartAction.SELECT_SLOT_2.value, now=7.0)
    assert engine.resolve_action("like", "detect", now=8.0) == SmartAction.LIGHT_ON.value
    # Expires after slot_timeout_sec
    assert engine.resolve_action("like", "detect", now=20.0) == SmartAction.AC_ON.value
