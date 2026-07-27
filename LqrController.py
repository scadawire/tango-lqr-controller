# Linear-quadratic regulator (LQR) controller.
#
# Like the sibling controllers (pid / two-point / n-point) this is a pure-compute
# Tango device that drives other Tango devices through DeviceProxy on a background
# regulation thread -- there is no protocol of its own.
#
# Unlike those controllers the LQR is a genuine multiple-input / multiple-output
# (MIMO) full-state-feedback law.  It reads a *vector* of sensor attributes into a
# state vector x (dimension n), and writes a *vector* of actor attributes from the
# control vector u (dimension m).  The gains are not tuned by hand: they are the
# optimal state feedback that minimises the quadratic cost
#
#     J = integral_0^inf ( x^T Q x + u^T R u ) dt
#
# for the linear plant  x_dot = A x + B u.  The gain is  K = R^-1 B^T P  (m x n)
# where P solves the continuous-time algebraic Riccati equation
#
#     A^T P + P A - P B R^-1 B^T P + Q = 0,
#
# and the control law drives the state to the reference x_ref:
#
#     u = -K (x - x_ref)  =  K (x_ref - x).
#
# Sensors and actors are configured as lists of "device.attribute" references:
#
#     SensorAttributes = ["motor.position", "motor.velocity"]
#     ActorAttributes  = ["motor.force"]
#
# Everything before the last "." is the Tango device name, the remainder is the
# attribute on that device.  Dimensions come from the matrices: A is n x n, B is
# n x m, Q is n x n and R is m x m; the sensor list must have n entries and the
# actor list m entries.  The default matrices are the textbook single-input double
# integrator (A = [[0,1],[0,0]], B = [[0],[1]]): state [position, velocity], one
# actuator.
#
# see also https://en.wikipedia.org/wiki/Linear-quadratic_regulator

import time
from tango import AttrQuality, AttrWriteType, DispLevel, DevState, Attr, CmdArgType, UserDefaultAttrProp, DeviceProxy
from tango.server import Device, attribute, command, DeviceMeta
from tango.server import class_property, device_property
from tango.server import run
import os
import json
from json import JSONDecodeError
from threading import Thread
# The control math is on tiny matrices, so numpy/scipy need no BLAS thread pool. Left at its
# default the pool is sized to the cpu count (dozens of threads on a big host), which together with
# the tango and omniORB threads overruns the device server's process TasksMax and kills it at start
# with "Resource temporarily unavailable". Cap the pools to one thread before numpy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
from scipy.linalg import solve_continuous_are

class LqrController(Device, metaclass=DeviceMeta):
    pass

    STATE_FILE = "lqr_state.json"
    MAX_DIM = 64
    __stateTarget = []          # reference state vector x_ref ([] => not set, no regulation)
    __enabled = False

    sensorStateCurrent = attribute(label="sensorStateCurrent", dtype=(float,),
        max_dim_x=MAX_DIM, display_level=DispLevel.EXPERT,
        access=AttrWriteType.READ, polling_period=1000,
        unit="S", format="8.4f")

    actorStateCurrent = attribute(label="actorStateCurrent", dtype=(float,),
        max_dim_x=MAX_DIM, display_level=DispLevel.EXPERT,
        access=AttrWriteType.READ, polling_period=1000,
        unit="A", format="8.4f")

    stateTarget = attribute(label="stateTarget", dtype=(float,),
        max_dim_x=MAX_DIM, display_level=DispLevel.EXPERT,
        access=AttrWriteType.READ_WRITE, polling_period=1000,
        unit="S", format="8.4f")

    enabled = attribute(label="enabled", dtype=bool,
        display_level=DispLevel.EXPERT,
        access=AttrWriteType.READ_WRITE, polling_period=1000,
        unit="*")

    difference = attribute(label="difference", dtype=(float,),
        max_dim_x=MAX_DIM, display_level=DispLevel.EXPERT,
        access=AttrWriteType.READ, polling_period=1000,
        unit="DELTA", format="8.4f")

    # Sensors and actors are "device.attribute" references (everything before the
    # last "." is the device, the rest the attribute).  The sensor list defines
    # the state vector x, the actor list the control vector u.
    SensorAttributes = device_property(dtype=str, default_value='["motor.position", "motor.velocity"]')
    ActorAttributes = device_property(dtype=str, default_value='["motor.force"]')
    Hysteresis = device_property(dtype=float, default_value=0)
    ActorMinControlInterval = device_property(dtype=float, default_value=0)
    # per-actuator output clamp; scalars apply to every actuator, the optional
    # ActorMinValues / ActorMaxValues JSON lists override per actuator.
    ActorMinValue = device_property(dtype=float, default_value=-10)
    ActorMaxValue = device_property(dtype=float, default_value=10)
    ActorMinValues = device_property(dtype=str, default_value="")
    ActorMaxValues = device_property(dtype=str, default_value="")
    # state-space plant model and quadratic cost weights, as JSON matrices
    LQR_A = device_property(dtype=str, default_value="[[0,1],[0,0]]")
    LQR_B = device_property(dtype=str, default_value="[[0],[1]]")
    LQR_Q = device_property(dtype=str, default_value="[[1,0],[0,1]]")
    LQR_R = device_property(dtype=str, default_value="[[1]]")
    stateTargetInitial = device_property(dtype=str, default_value="")
    enabledInitial = device_property(dtype=bool, default_value=False)
    regulateInterval = device_property(dtype=float, default_value=1)
    K = 0                       # optimal feedback gain matrix (m x n), computed at init
    _sensorProxies = 0          # parallel lists: DeviceProxy + attribute name, per sensor
    _sensorNames = 0
    _actorProxies = 0           # parallel lists: DeviceProxy + attribute name, per actor
    _actorNames = 0
    _actorMin = 0
    _actorMax = 0
    __lastChanged = time.time()

    def read_sensorStateCurrent(self):
        return list(self.getSensorState()), time.time(), AttrQuality.ATTR_VALID

    def read_actorStateCurrent(self):
        return list(self.getActorState()), time.time(), AttrQuality.ATTR_VALID

    def read_difference(self):
        return list(self.getDifference()), time.time(), AttrQuality.ATTR_VALID

    def read_stateTarget(self):
        return list(self.__stateTarget), time.time(), AttrQuality.ATTR_VALID

    def write_stateTarget(self, attr):
        self.__stateTarget = list(attr)

    def read_enabled(self):
        return self.__enabled, time.time(), AttrQuality.ATTR_VALID

    def write_enabled(self, attr):
        self.__enabled = attr

    @command()
    def regulateLoop(self):
        while(1):
            try:
                self.regulate()
            except Exception as e:
                self.error_stream("regulate error: %s", str(e))
            time.sleep(self.regulateInterval)

    def readAttributeFloat(self, device, name):
        attribute = device.read_attribute(name)
        value = attribute.value
        if(attribute.type == CmdArgType.DevString):
            value = float(value)
        return value

    def getSensorState(self):
        # measured state vector x, one entry per configured sensor attribute
        values = []
        for device, name in zip(self._sensorProxies, self._sensorNames):
            values.append(float(self.readAttributeFloat(device, name)))
        return np.array(values, dtype=float)

    def getActorState(self):
        # current control vector u; an unreadable actuator defaults to 0
        values = []
        for device, name in zip(self._actorProxies, self._actorNames):
            value = 0
            try:
                value = float(self.readAttributeFloat(device, name))
            except Exception:
                pass
            values.append(value)
        return np.array(values, dtype=float)

    def getDifference(self):
        # tracking error x_ref - x
        return np.array(self.__stateTarget, dtype=float) - self.getSensorState()

    def computeGain(self):
        # Solve the continuous-time algebraic Riccati equation and return the
        # optimal feedback gain K = R^-1 B^T P as an m x n matrix.
        A = np.array(json.loads(self.LQR_A), dtype=float)
        B = np.array(json.loads(self.LQR_B), dtype=float)
        Q = np.array(json.loads(self.LQR_Q), dtype=float)
        R = np.array(json.loads(self.LQR_R), dtype=float)
        if B.ndim == 1:
            B = B.reshape(-1, 1)
        if R.ndim == 0:
            R = R.reshape(1, 1)
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.solve(R, B.T @ P)  # R^-1 B^T P
        return np.atleast_2d(np.asarray(K, dtype=float))

    def computeControl(self, difference):
        # LQR control law u = K (x_ref - x), clamped per actuator to its limits
        control = self.K @ np.asarray(difference, dtype=float)
        return np.array([
            max(self._actorMin[i], min(self._actorMax[i], float(control[i])))
            for i in range(len(control))
        ], dtype=float)

    def regulate(self):
        if(len(self.__stateTarget) == 0):
            self.debug_stream("no stateTarget given")
            return # not allowed to change again
        if(self.__enabled == False):
            self.debug_stream("Currently not enabled")
            return # not allowed to change again
        if(len(self.__stateTarget) != len(self._sensorNames)):
            self.error_stream("stateTarget dimension does not match sensor count")
            return

        if((time.time() - self.__lastChanged ) < self.ActorMinControlInterval):
            self.debug_stream("no regulation: min control interval not reached")
            return # not allowed to change again
        difference = self.getDifference()
        if(np.linalg.norm(difference) < self.Hysteresis):
            self.debug_stream("no regulation: hysteresis suppression")
            return # difference is in bounds of hysterese

        self.debug_stream("current sensor state: %s", str(self.getSensorState()))
        self.debug_stream("current target state: %s", str(self.__stateTarget))
        self.debug_stream("difference: %s", str(difference))

        # Calculate control vector by using the LQR state-feedback law
        newActorValues = self.computeControl(difference)
        self.__lastChanged = time.time()
        self.info_stream("changing actors to %s", str(newActorValues))
        for i in range(len(self._actorNames)):
            device = self._actorProxies[i]
            name = self._actorNames[i]
            newActorValue = float(newActorValues[i])
            actorAttribute = device.read_attribute(name)
            if(actorAttribute.type == CmdArgType.DevString):
                newActorValue = str(newActorValue)
            device.write_attribute(name, newActorValue)
        self.save_state()

    def resolveAttributes(self, referencesJson):
        # parse ["device.attribute", ...] into parallel (proxy, attribute) lists;
        # everything before the last "." is the device, the remainder the attribute
        proxies = []
        names = []
        for reference in json.loads(referencesJson):
            deviceName, _, attributeName = reference.rpartition(".")
            proxies.append(DeviceProxy(deviceName))
            names.append(attributeName)
        return proxies, names

    def resolveLimits(self, scalar, listJson, count):
        if listJson != "":
            values = [float(v) for v in json.loads(listJson)]
            return [values[i] if i < len(values) else float(scalar) for i in range(count)]
        return [float(scalar)] * count

    def init_device(self):
        self.set_state(DevState.INIT)
        self.get_device_properties(self.get_device_class())
        self._sensorProxies, self._sensorNames = self.resolveAttributes(self.SensorAttributes)
        self._actorProxies, self._actorNames = self.resolveAttributes(self.ActorAttributes)
        self._actorMin = self.resolveLimits(self.ActorMinValue, self.ActorMinValues, len(self._actorNames))
        self._actorMax = self.resolveLimits(self.ActorMaxValue, self.ActorMaxValues, len(self._actorNames))
        self.K = self.computeGain()
        if self.K.shape != (len(self._actorNames), len(self._sensorNames)):
            self.error_stream("gain shape %s does not match %d actors x %d sensors",
                              str(self.K.shape), len(self._actorNames), len(self._sensorNames))
        self.info_stream("LQR gain K:\n%s", str(self.K))
        if self.stateTargetInitial != "":
            self.__stateTarget = [float(v) for v in json.loads(self.stateTargetInitial)]
        self.applyInitialProperties()
        self.load_state()
        Thread(target=self.regulateLoop).start()
        self.set_state(DevState.ON)

    def applyInitialProperties(self):
        # the properties of the device are what it starts from - a saved state only overrides
        # them afterwards. without this a device that has no state file yet ignores its whole
        # configuration and stays at the class defaults, disabled, so it never regulates at all
        if self.stateTargetInitial != "":
            self.__stateTarget = [float(v) for v in json.loads(self.stateTargetInitial)]
        self.__enabled = self.enabledInitial

    def save_state(self):
        state = {
            "stateTarget": self.__stateTarget,
            "enabled": self.__enabled,
        }
        with open(self.STATE_FILE, "w") as f:
            json.dump(state, f)

    def load_state(self):
        if not os.path.exists(self.STATE_FILE):
            return
        try:
            with open(self.STATE_FILE) as f:
                state = json.load(f)
                self.__stateTarget = state.get("stateTarget", self.__stateTarget)
                self.__enabled = state.get("enabled", self.enabledInitial)
        except (OSError, JSONDecodeError):
            pass

if __name__ == "__main__":
    deviceServerName = os.getenv("DEVICE_SERVER_NAME")
    run({deviceServerName: LqrController})
