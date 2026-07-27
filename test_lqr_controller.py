"""
Unit test for LqrController -- exercises the regulation logic without a Tango bus.

The controller has no protocol of its own; it reads a vector of sensor Tango
attributes into a state x and drives a vector of actor Tango attributes with the
optimal LQR control u = K (x_ref - x) on a background thread. The tests replace the
DeviceProxy objects with in-process mocks and call the real LqrController methods
as unbound functions against a lightweight State stub, following the same pattern
as the other drivers' test suites.

A real scipy.linalg.solve_continuous_are drives the Riccati/gain math -- only the
Tango I/O is mocked.

Usage:
    python test_lqr_controller.py
"""

import sys
import os
import functools
import tempfile
import json
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from tango import CmdArgType

from LqrController import LqrController


# ===========================================================================
#  Mock Tango DeviceProxy
# ===========================================================================

class MockAttr:
    def __init__(self, value, dtype):
        self.value = value
        self.type = dtype


class MockDevice:
    """Stand-in for a Tango DeviceProxy holding a named attribute store."""
    def __init__(self):
        self.store = {}
        self.writes = []

    def set_attr(self, name, value, dtype=CmdArgType.DevDouble):
        self.store[name] = MockAttr(value, dtype)

    def read_attribute(self, name):
        if name not in self.store:
            raise KeyError("no such attribute: %s" % name)
        return self.store[name]

    def write_attribute(self, name, value):
        self.writes.append((name, value))
        if name in self.store:
            self.store[name].value = value
        else:
            self.store[name] = MockAttr(value, CmdArgType.DevDouble)


# ===========================================================================
#  State carrier -- method lookups fall through to LqrController
# ===========================================================================

class State:
    def __init__(self):
        # default double-integrator model: state [position, velocity], one force
        self.LQR_A = "[[0,1],[0,0]]"
        self.LQR_B = "[[0],[1]]"
        self.LQR_Q = "[[1,0],[0,1]]"
        self.LQR_R = "[[1]]"
        self.Hysteresis = 0.0
        self.ActorMinControlInterval = 0.0
        self.ActorMinValue = -10.0
        self.ActorMaxValue = 10.0
        self.ActorMinValues = ""
        self.ActorMaxValues = ""
        self.enabledInitial = False

        # one device exposing every sensor and actor attribute
        self.device = MockDevice()
        self._sensorProxies = [self.device, self.device]
        self._sensorNames = ["position", "velocity"]
        self._actorProxies = [self.device]
        self._actorNames = ["force"]
        self._actorMin = [self.ActorMinValue]
        self._actorMax = [self.ActorMaxValue]

        # optimal gain from the real Riccati solver
        self.K = LqrController.computeGain(self)

        # write to a throwaway state file so save_state() never touches cwd
        fd, path = tempfile.mkstemp(prefix="lqr_state_", suffix=".json")
        os.close(fd)
        os.remove(path)
        self.STATE_FILE = path

        self.logs = []

    # mirror pytango stream signature: message rendered as `msg % args`
    def _log(self, level, msg, *args):
        self.logs.append((level, msg % args if args else msg))

    def debug_stream(self, msg, *a): self._log("DEBUG", msg, *a)
    def info_stream(self, msg, *a):  self._log("INFO", msg, *a)
    def warn_stream(self, msg, *a):  self._log("WARN", msg, *a)
    def error_stream(self, msg, *a): self._log("ERROR", msg, *a)

    def __getattr__(self, name):
        attr = getattr(LqrController, name, None)
        if callable(attr):
            return functools.partial(attr, self)
        if attr is not None:
            return attr
        raise AttributeError("'State' has no attribute '%s'" % name)

    def cleanup(self):
        if os.path.exists(self.STATE_FILE):
            os.remove(self.STATE_FILE)


def make_state(position=0.0, velocity=0.0, target=None, enabled=True,
               actor=0.0, sensor_type=CmdArgType.DevDouble,
               actor_type=CmdArgType.DevDouble):
    s = State()
    s.device.set_attr("position", position, sensor_type)
    s.device.set_attr("velocity", velocity, sensor_type)
    s.device.set_attr("force", actor, actor_type)
    if target is not None:
        LqrController.write_stateTarget(s, target)
    LqrController.write_enabled(s, enabled)
    # move the last-change timestamp into the past so the interval gate is open
    setattr(s, "_LqrController__lastChanged", 0.0)
    return s


# ===========================================================================
#  Test harness
# ===========================================================================

passed = 0
failed = 0
errors = []


def assert_equal(name, actual, expected, tolerance=None):
    global passed, failed
    ok = abs(actual - expected) <= tolerance if tolerance is not None else actual == expected
    if ok:
        passed += 1
        print("  PASS  %s" % name)
    else:
        failed += 1
        msg = "  FAIL  %s: expected %r, got %r" % (name, expected, actual)
        print(msg)
        errors.append(msg)


def assert_true(name, value):  assert_equal(name, bool(value), True)
def assert_false(name, value): assert_equal(name, bool(value), False)


# ===========================================================================
#  Gain computation (Riccati)
# ===========================================================================

def test_compute_gain_shape_and_sign():
    print("\n-- computeGain: shape and sign for double integrator --")
    s = State()
    K = LqrController.computeGain(s)
    assert_equal("gain is m x n (1 x 2)", K.shape, (1, 2))
    # For A=[[0,1],[0,0]], B=[[0],[1]], Q=I, R=1 the analytic gain is [1, sqrt(3)]
    assert_equal("k_position ~ 1", float(K[0, 0]), 1.0, tolerance=1e-6)
    assert_equal("k_velocity ~ sqrt(3)", float(K[0, 1]), np.sqrt(3.0), tolerance=1e-6)
    s.cleanup()


# ===========================================================================
#  Sensor / actor / difference vectors
# ===========================================================================

def test_get_sensor_state():
    print("\n-- getSensorState --")
    s = make_state(position=2.0, velocity=-1.0)
    x = LqrController.getSensorState(s)
    assert_equal("position component", float(x[0]), 2.0)
    assert_equal("velocity component", float(x[1]), -1.0)
    s.cleanup()

    s = make_state(position="3.5", velocity="0.5", sensor_type=CmdArgType.DevString)
    x = LqrController.getSensorState(s)
    assert_equal("casts string sensor to float", float(x[0]), 3.5, tolerance=1e-9)
    s.cleanup()


def test_get_actor_state_missing_defaults_zero():
    print("\n-- getActorState: unreadable actor defaults to 0 --")
    s = make_state(actor=4.0)
    assert_equal("reads numeric actor", float(LqrController.getActorState(s)[0]), 4.0)
    s.device.store.pop("force")
    assert_equal("missing actor -> 0", float(LqrController.getActorState(s)[0]), 0.0)
    s.cleanup()


def test_get_difference():
    print("\n-- getDifference (x_ref - x) --")
    s = make_state(position=1.0, velocity=2.0, target=[5.0, 0.0])
    d = LqrController.getDifference(s)
    assert_equal("position error", float(d[0]), 4.0)
    assert_equal("velocity error", float(d[1]), -2.0)
    s.cleanup()


# ===========================================================================
#  regulate() guard conditions
# ===========================================================================

def test_regulate_no_target():
    print("\n-- regulate: no target set --")
    s = make_state(position=0.0, target=None, enabled=True)
    LqrController.regulate(s)
    assert_equal("no actor write without target", len(s.device.writes), 0)
    s.cleanup()


def test_regulate_disabled():
    print("\n-- regulate: disabled --")
    s = make_state(position=0.0, target=[5.0, 0.0], enabled=False)
    LqrController.regulate(s)
    assert_equal("no actor write when disabled", len(s.device.writes), 0)
    s.cleanup()


def test_regulate_dimension_mismatch():
    print("\n-- regulate: target dimension mismatch --")
    s = make_state(position=0.0, target=[5.0], enabled=True)  # 1 entry, 2 sensors
    LqrController.regulate(s)
    assert_equal("mismatched target -> no write", len(s.device.writes), 0)
    s.cleanup()


def test_regulate_min_interval():
    print("\n-- regulate: min control interval not reached --")
    s = make_state(position=0.0, target=[5.0, 0.0], enabled=True)
    s.ActorMinControlInterval = 3600.0
    import time
    setattr(s, "_LqrController__lastChanged", time.time())  # just changed
    LqrController.regulate(s)
    assert_equal("interval gate suppresses write", len(s.device.writes), 0)
    s.cleanup()


def test_regulate_hysteresis():
    print("\n-- regulate: hysteresis suppression --")
    s = make_state(position=4.9, velocity=0.0, target=[5.0, 0.0], enabled=True)  # |err| = 0.1
    s.Hysteresis = 1.0
    LqrController.regulate(s)
    assert_equal("error inside hysteresis -> no write", len(s.device.writes), 0)
    s.cleanup()


# ===========================================================================
#  regulate() / computeControl control action
# ===========================================================================

def test_control_law_drives_toward_target():
    print("\n-- computeControl: u = K (x_ref - x) --")
    # position below target, at rest -> positive force to accelerate toward it
    s = make_state(position=0.0, velocity=0.0, target=[5.0, 0.0], enabled=True)
    d = LqrController.getDifference(s)
    u = LqrController.computeControl(s, d)
    # analytic: u = 1*(5-0) + sqrt(3)*(0-0) = 5
    assert_equal("force accelerates toward target", float(u[0]), 5.0, tolerance=1e-6)
    assert_true("positive error -> positive control", u[0] > 0)
    s.cleanup()


def test_control_velocity_damping():
    print("\n-- computeControl: moving toward target is damped --")
    # already at target position but moving away with velocity 2 -> braking force
    s = make_state(position=5.0, velocity=2.0, target=[5.0, 0.0], enabled=True)
    d = LqrController.getDifference(s)
    u = LqrController.computeControl(s, d)
    # u = 1*0 + sqrt(3)*(0-2) = -2*sqrt(3)
    assert_equal("velocity damped", float(u[0]), -2.0 * np.sqrt(3.0), tolerance=1e-6)
    s.cleanup()


def test_regulate_writes_actor():
    print("\n-- regulate: writes the control vector to the actor --")
    s = make_state(position=0.0, velocity=0.0, target=[5.0, 0.0], enabled=True)
    LqrController.regulate(s)
    assert_equal("actor written once", len(s.device.writes), 1)
    name, value = s.device.writes[0]
    assert_equal("writes to force attribute", name, "force")
    assert_true("positive control written", value > 0)
    s.cleanup()


def test_control_clamped_to_limits():
    print("\n-- computeControl: output clamped per actuator --")
    s = make_state(position=0.0, velocity=0.0, target=[1e6, 0.0], enabled=True)
    u = LqrController.computeControl(s, LqrController.getDifference(s))
    assert_true("clamped at ActorMaxValue", u[0] <= s.ActorMaxValue + 1e-9)
    s.cleanup()

    s = make_state(position=0.0, velocity=0.0, target=[-1e6, 0.0], enabled=True)
    u = LqrController.computeControl(s, LqrController.getDifference(s))
    assert_true("clamped at ActorMinValue", u[0] >= s.ActorMinValue - 1e-9)
    s.cleanup()


def test_regulate_string_actor():
    print("\n-- regulate: string-typed actor receives a string --")
    s = make_state(position=0.0, velocity=0.0, target=[5.0, 0.0], enabled=True,
                   actor="0", actor_type=CmdArgType.DevString)
    LqrController.regulate(s)
    _, value = s.device.writes[0]
    assert_true("actor value coerced to str", isinstance(value, str))
    s.cleanup()


def test_regulate_updates_last_changed():
    print("\n-- regulate: last-changed timestamp advances after a write --")
    s = make_state(position=0.0, velocity=0.0, target=[5.0, 0.0], enabled=True)
    before = getattr(s, "_LqrController__lastChanged")
    LqrController.regulate(s)
    after = getattr(s, "_LqrController__lastChanged")
    assert_true("lastChanged advanced", after > before)
    s.cleanup()


# ===========================================================================
#  MIMO: two inputs, two outputs
# ===========================================================================

def test_mimo_gain_and_control():
    print("\n-- MIMO: 2-input decoupled double integrator --")
    s = State()
    # two independent double integrators stacked: states [p1, v1, p2, v2],
    # inputs [f1, f2]
    s.LQR_A = "[[0,1,0,0],[0,0,0,0],[0,0,0,1],[0,0,0,0]]"
    s.LQR_B = "[[0,0],[1,0],[0,0],[0,1]]"
    s.LQR_Q = "[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]"
    s.LQR_R = "[[1,0],[0,1]]"
    s._sensorNames = ["p1", "v1", "p2", "v2"]
    s._sensorProxies = [s.device] * 4
    s._actorNames = ["f1", "f2"]
    s._actorProxies = [s.device, s.device]
    s._actorMin = [-100.0, -100.0]
    s._actorMax = [100.0, 100.0]
    s.K = LqrController.computeGain(s)
    assert_equal("gain is 2 x 4", s.K.shape, (2, 4))

    for n, v in [("p1", 0.0), ("v1", 0.0), ("p2", 0.0), ("v2", 0.0), ("f1", 0.0), ("f2", 0.0)]:
        s.device.set_attr(n, v)
    LqrController.write_stateTarget(s, [3.0, 0.0, -4.0, 0.0])
    LqrController.write_enabled(s, True)
    setattr(s, "_LqrController__lastChanged", 0.0)

    u = LqrController.computeControl(s, LqrController.getDifference(s))
    # decoupled: f1 responds to axis-1 error (+3 -> +), f2 to axis-2 error (-4 -> -)
    assert_true("input 1 positive for +position error", u[0] > 0)
    assert_true("input 2 negative for -position error", u[1] < 0)
    s.cleanup()


# ===========================================================================
#  State persistence
# ===========================================================================

def test_save_and_load_state():
    print("\n-- save_state / load_state round-trip --")
    s = make_state(position=0.0, target=[42.0, 0.0], enabled=True)
    LqrController.save_state(s)
    assert_true("state file created", os.path.exists(s.STATE_FILE))

    with open(s.STATE_FILE) as f:
        raw = json.load(f)
    assert_equal("target persisted", raw["stateTarget"], [42.0, 0.0])
    assert_equal("enabled persisted", raw["enabled"], True)

    s2 = State()
    s2.STATE_FILE = s.STATE_FILE
    LqrController.load_state(s2)
    assert_equal("target restored", getattr(s2, "_LqrController__stateTarget"), [42.0, 0.0])
    assert_equal("enabled restored", getattr(s2, "_LqrController__enabled"), True)
    s.cleanup()
    s2.cleanup()


def test_initial_properties_seed_a_device_without_state_file():
    print("\n-- initial properties seed a device that has no state file --")
    s = State()
    s.STATE_FILE = s.STATE_FILE + ".does-not-exist"
    s.stateTargetInitial = "[37.0, 0.0]"
    s.enabledInitial = True
    LqrController.applyInitialProperties(s)
    LqrController.load_state(s)  # nothing to restore, and it must not undo the properties
    assert_equal("target taken from the property", getattr(s, "_LqrController__stateTarget"), [37.0, 0.0])
    assert_equal("enabled taken from the property", getattr(s, "_LqrController__enabled"), True)


def test_load_state_missing_file():
    print("\n-- load_state: missing file is a no-op --")
    s = State()
    s.STATE_FILE = s.STATE_FILE + ".does-not-exist"
    LqrController.load_state(s)  # must not raise
    assert_equal("target unchanged (empty)",
                 getattr(s, "_LqrController__stateTarget"), [])
    s.cleanup()


# ===========================================================================
#  read/write attribute accessors
# ===========================================================================

def test_target_and_enabled_accessors():
    print("\n-- stateTarget / enabled accessors --")
    s = State()
    LqrController.write_stateTarget(s, [33.0, 1.0])
    value, _, _ = LqrController.read_stateTarget(s)
    assert_equal("target write/read", value, [33.0, 1.0])

    LqrController.write_enabled(s, True)
    value, _, _ = LqrController.read_enabled(s)
    assert_equal("enabled write/read", value, True)
    s.cleanup()


# ===========================================================================
#  Main
# ===========================================================================

def main():
    global failed
    print("=" * 60)
    print("  LqrController Unit Test")
    print("=" * 60)
    try:
        test_compute_gain_shape_and_sign()
        test_get_sensor_state()
        test_get_actor_state_missing_defaults_zero()
        test_get_difference()
        test_regulate_no_target()
        test_regulate_disabled()
        test_regulate_dimension_mismatch()
        test_regulate_min_interval()
        test_regulate_hysteresis()
        test_control_law_drives_toward_target()
        test_control_velocity_damping()
        test_regulate_writes_actor()
        test_control_clamped_to_limits()
        test_regulate_string_actor()
        test_regulate_updates_last_changed()
        test_mimo_gain_and_control()
        test_save_and_load_state()
        test_initial_properties_seed_a_device_without_state_file()
        test_load_state_missing_file()
        test_target_and_enabled_accessors()
    except Exception:
        traceback.print_exc()
        failed += 1

    total = passed + failed
    print("\n%s" % ("=" * 60))
    print("  Results: %d/%d passed, %d failed" % (passed, total, failed))
    if errors:
        print("\n  Failures:")
        for e in errors:
            print("    %s" % e)
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
