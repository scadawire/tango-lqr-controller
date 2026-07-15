# tango-lqr-controller

scadawire/tango-controls virtual device that regulates a plant with a linear-quadratic
regulator (LQR).

Unlike the pid / two-point / n-point controllers, the LQR is a genuine
multiple-input / multiple-output (MIMO) full-state-feedback controller. It reads a
vector of sensor attributes into a state `x` and drives a vector of actor attributes
with the control `u`.

The feedback gain is not tuned by hand: it is the optimal gain `K = R⁻¹BᵀP` (where `P`
solves the continuous-time algebraic Riccati equation) that minimises the quadratic cost
`J = ∫ (xᵀQx + uᵀRu) dt` for the linear plant `ẋ = Ax + Bu`. The control law tracks a
reference state: `u = K (x_ref − x)`.

## Configuration (device properties)

| property | meaning |
| --- | --- |
| `SensorAttributes` | JSON list of `"device.attribute"` refs; defines the state vector `x` (length `n`) |
| `ActorAttributes` | JSON list of `"device.attribute"` refs; defines the control vector `u` (length `m`) |
| `LQR_A` | `n × n` system matrix (JSON) |
| `LQR_B` | `n × m` input matrix (JSON) |
| `LQR_Q` | `n × n` state cost weight (JSON) |
| `LQR_R` | `m × m` control cost weight (JSON) |
| `ActorMinValue` / `ActorMaxValue` | scalar output clamp applied to every actuator |
| `ActorMinValues` / `ActorMaxValues` | optional JSON lists overriding the clamp per actuator |
| `Hysteresis` | dead-band on `‖x_ref − x‖` below which no control update is issued |
| `ActorMinControlInterval` | minimum seconds between actuator writes |
| `regulateInterval` | control loop period in seconds |
| `stateTargetInitial` | JSON list, initial reference state |
| `enabledInitial` | whether regulation starts enabled |

In `"device.attribute"` everything before the last `.` is the Tango device name and the
remainder is the attribute on that device.

The defaults model the textbook single-input double integrator — state
`[position, velocity]` driven by one `force` (`A = [[0,1],[0,0]]`, `B = [[0],[1]]`,
`Q = I`, `R = [[1]]`), which yields the analytic gain `K = [1, √3]`.

## Attributes

`sensorStateCurrent`, `actorStateCurrent` and `difference` are read-only spectra;
`stateTarget` (the reference `x_ref`) and `enabled` are read-write.

## Run

```bash
pip install -r requirements.txt
python LqrController.py <instance>
python test_lqr_controller.py
```
