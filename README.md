# ANYloads

Load definitions and their evaluation, independent of any solver, geometry or
mesh. ANYloads owns how a load is *defined* and *evaluated*; applications
(ANYfem, ANYworkspaceAI) attach definitions to their own models and hand over
points, so the same definition gives the same pressure everywhere.

```python
import numpy as np
from anyloads import CaseContext, PressureField, PressureTable, trust_code

case = CaseContext(number=2, name="storm", time=3.0, parameters={"draft": 2.0})
points = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 1.5], [0.0, 0.0, 2.5]])  # metres

# An equation
PressureField(expression="1025 * g * max(0, draft - z)").evaluate(case, points)

# Your own code (runs only if trusted; see below)
code = """
def pressure(case, x, y, z):
    return 1025 * 9.81 * max(0.0, 2.0 + 0.1 * case - z)
"""
trust_code(code)
PressureField(code=code).evaluate(case, points)

# A table: rows of  case, x, y, z, pressure  (CSV, TSV, text, .xlsx)
table = PressureTable.from_file("loads.csv", key="time", interpolate_time=True)
PressureField(table=table).evaluate(case, points)
```

A field returns a pressure *magnitude*; `fluid_sign(...)` turns it into a
pressure signed along a surface normal for a given fluid side.

## Envelopes: when a load acts

A load in a long time history is one load that says *when* it acts, not a copy in
every load case. An `Envelope` multiplies it by a factor that is zero outside a
window and, inside, comes from an equation or a table of points:

```python
from anyloads import Envelope

# acts from load case 20 to 300 (both inclusive), ramped in over 4 s of its own clock
Envelope(start=20, stop=300, expression="min(1, tau / 4)")
# acts between 10 s and 50 s of case time
Envelope(by="time", start=10, stop=50, expression="0.3 + 0.4 * sin(omega * t)")
# a ramp in, a plateau and a ramp out (linear, held at the ends)
Envelope(points=((0, 0), (10, 1), (50, 1), (60, 0)))

Envelope(start=20, stop=300).factor(case)   # 1.0 inside the window, 0.0 outside
```

An expression reads `t` (case time), `number` (load case number), `k` (steps since the
window opened), `tau` (seconds since it opened; needs a window by time, or the caller's
`start_time`), the case parameters and the usual constants and functions. Several loads
each carry their own envelope and simply add.

## Equations

A formula of `x, y, z` (metres), the case time `t`, the case's named parameters
and `g`, `pi`, `e`, with `abs sqrt exp log sin cos tan tanh sinh cosh min max
clip where sign`. It is parsed, never run with `eval`.

## Code and trust

`def pressure(case, x, y, z)` may also declare `t`, `name` and `parameters`; it is
called per point, or once with arrays when `code_vectorized`. **Code is never run
because a file says so.** Parsing only checks it. It runs only when its SHA-256
is in the per-user trust list (`trusted_code.json` in the user config directory,
or the file in `ANYLOADS_TRUSTED_CODE_FILE`), which lives outside any project.
Typing code into an application trusts it; code that arrives in a file does not
until the user approves it (`trust_code`). Trust is per exact text. Trusting code
means it runs with your account's full access.

## Tables

Rows `(case,) x, y, z, pressure`, with a header or without (`[key,] x, y, z,
pressure`). `key` is `"number"`, `"time"` (optionally `interpolate_time`) or
`"name"`, or `None` for one map. Points map by `"nearest"` or `"idw"`;
`max_distance` refuses a point with nothing near it; `length_scale` converts
coordinates to metres and `PressureField.scale` converts pressure to pascals. The
path and SHA-256 are recorded and a changed file is refused. Excel needs
`pip install ANYloads[excel]`.

## Load case number

`CaseContext.number` is 1, 2, 3 ...; the application decides numbering (ANYfem
numbers cases in creation order and a series step as step + 1).

## Line loads (Morison)

`anyloads.marine_line.line_morison_force` gives the force in newtons on one end of a fully
submerged line segment (mooring line, cable), in world axes and SI units. `D` is the
diameter, `L` the length the end represents now, `V` its displaced volume, `rho` the fluid
density and `w` the fluid velocity minus the line velocity. Subscript `n` is the part normal
to the line and `t` the part along it:

- drag: `0.5 rho D L Cd_n |w_n| w_n + 0.5 rho pi D L Cd_t |w_t| w_t`
- fluid inertia: `rho V (Cm_n a_fluid_n + Cm_t a_fluid_t)`
- added mass: `-rho V (Ca_n a_line_n + Ca_t a_line_t)`

`Cm` and `Ca` are given separately; `Cm = 1 + Ca` is not assumed. Buoyancy is not included:
the line mechanics own it. The caller must keep the line submerged; wetting is not checked
here. The result also holds the analytic derivatives with respect to both velocities, both
accelerations, the line axis and `L`. `relative_drag_power` is the drag dotted with `w` in
watts, so it is never negative; the field of that name in `anyloads.marine` uses the line
velocity minus the fluid velocity and has the opposite sign.

```python
from anyloads.marine_line import LineHydrodynamics, line_morison_force

line = LineHydrodynamics(diameter=0.1, drag_normal=1.0, drag_tangential=0.0,
                         added_mass_normal=1.0, added_mass_tangential=0.0,
                         inertia_normal=2.0, inertia_tangential=1.0)
still = [0.0, 0.0, 0.0]
load = line_morison_force(line, 1000.0, 2.0, 0.0157, [0.0, 2.0, 0.0], still, still, still,
                          [1.0, 0.0, 0.0])
load.force   # [0, 400, 0] N: 2 m/s across the line
```

## Use from an LLM (MCP)

The package provides the `loads` domain to the `anyxmcp` host (entry point group
`anyxmcp.providers`); it needs no extra dependency. Operations: `check_expression`,
`evaluate_expression`, `table_summary`, `table_interpolate`, `wave_kinematics`,
`jonswap`, `morison_force`.

```console
anyxmcp serve --domains loads --root <folder with pressure tables>
```

Limits: all operations only read. Python pressure code cannot be run or trusted.
Tables are read only under the root and keep the file's pressure unit. At most 500
points or frequency bins per call. Waves are one linear Airy component without
current; envelopes, pressure histories and spectral realizations are not offered.

Licensed under MPL-2.0.
