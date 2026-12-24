"""MCP provider for ANYloads (domain ``loads``): transport-neutral data.

Exposes pressure expressions (check and evaluate, through the package's parsed
whitelist), pressure tables read from files under the allowed root, linear wave
kinematics, JONSWAP bins and Morison force.  Python pressure code is not
reachable: no operation takes code, and nothing here runs or trusts it.

The module describes operations as plain data for the ``anyxmcp.providers``
contract, version 1.  It imports no MCP or LLM package and no numerics until a
call needs them.
"""

from __future__ import annotations

class Refusal(ValueError):
    """A typed refusal: ``code`` is stable, ``path`` and ``details`` are optional."""

    def __init__(self, code, message, *, path=None, details=None):
        super().__init__(message)
        self.code, self.path, self.details = code, path, dict(details or {})


_TYPES = {"string": str, "boolean": bool, "object": dict, "array": (list, tuple),
          "number": (int, float), "integer": int}


def _check(value, schema, path):
    """Strict check of the schema keywords used here; a direct call gets the same refusals as the host."""

    def bad(text):
        raise Refusal("BAD_ARGUMENTS", f"{path}: {text}", path=path)

    kinds = schema.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if not any(isinstance(value, _TYPES[k]) and (k == "boolean" or not isinstance(value, bool)) for k in kinds):
            bad(f"must be {' or '.join(kinds)}")
    if "enum" in schema and value not in schema["enum"]:
        bad(f"must be one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not -_HUGE <= value <= _HUGE:
            bad("must be a finite number")
        if value < schema.get("minimum", value) or value > schema.get("maximum", value):
            bad("is out of range")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            bad(f"must be greater than {schema['exclusiveMinimum']}")
    if isinstance(value, str) and len(value) > schema.get("maxLength", len(value)):
        bad("is too long")
    if isinstance(value, (list, tuple)):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            bad("has the wrong number of items")
        for index, item in enumerate(value):
            _check(item, schema.get("items", {}), f"{path}[{index}]")
    if isinstance(value, dict):
        known = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        missing = [name for name in schema.get("required", ()) if name not in value]
        if missing:
            bad(f"missing {missing}")
        for name, item in value.items():
            if name in known:
                _check(item, known[name], f"{path}.{name}")
            elif extra is False:
                bad(f"unknown field {name!r}")
            elif isinstance(extra, dict):
                _check(item, extra, f"{path}.{name}")


_HUGE = 1.7976931348623157e308


def _object(properties, required=()):
    return {"type": "object", "additionalProperties": False, "properties": properties, "required": list(required)}


def _text(description, **extra):
    return {"type": "string", "description": description, **extra}


def _number(description, **extra):
    return {"type": "number", "description": description, **extra}


def _integer(description, **extra):
    return {"type": "integer", "description": description, **extra}


def _flag(description):
    return {"type": "boolean", "description": description}


_PAGE = {
    "limit": _integer("Items returned, default 50", minimum=1, maximum=500),
    "offset": _integer("Items skipped, default 0", minimum=0),
}


def _paged(items, arguments, key):
    limit, offset = arguments.get("limit", 50), arguments.get("offset", 0)
    return {"total": len(items), "offset": offset, "limit": limit, key: items[offset:offset + limit]}


def _operation(name, effect, summary, properties, required=()):
    return {"name": name, "effect": effect, "summary": summary, "input_schema": _object(properties, required)}


class _Session:
    def __init__(self, context):
        self._context = context

    def call(self, name, arguments):
        schema = next((op["input_schema"] for op in OPERATIONS if op["name"] == name), None)
        if schema is None:
            raise Refusal("UNKNOWN_OPERATION", f"no operation {name!r}")
        _check(arguments, schema, "$")
        return getattr(self, "_do_" + name)(arguments)

    def close(self):
        pass

_VECTOR = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}


def _vector(description):
    return {**_VECTOR, "description": description}


_POINTS = {"type": "array", "minItems": 1, "maxItems": 500, "items": _VECTOR,
           "description": "Points [[x,y,z],...], m"}
_PARAMETERS = {"type": "object", "additionalProperties": {"type": "number"},
               "description": "Named numbers the formula reads, e.g. {\"rho\":1025}"}
_EXPRESSION = _text("Formula of x,y,z (m), t, parameters, g, pi, e; functions abs sqrt exp log sin cos tan "
                    "tanh sinh cosh min max clip where sign", maxLength=500)
_TABLE = {
    "path": _text("Pressure table file under the allowed root (csv, tsv, txt, xlsx): [case,] x, y, z, pressure"),
    "key": _text("What the case column holds; 'none' = no case column, all rows are one map",
                 enum=["number", "time", "name", "none"]),
    "length_scale": _number("Factor from the file's x,y,z to m (1 = m, 0.001 = mm)", exclusiveMinimum=0),
    "sheet": _text("Excel sheet, default the first"),
    "columns": {"type": "object", "additionalProperties": {"type": ["string", "integer"], "minimum": 0},
                "description": "Override columns: key,x,y,z,pressure -> header name or 0-based position"},
}
_POSITIVE_VALUES = {"type": "array", "minItems": 1, "maxItems": 500,
                    "items": {"type": "number", "exclusiveMinimum": 0}}

OPERATIONS = (
    _operation("check_expression", "read", "Check a pressure formula and list the names it reads; nothing is evaluated",
               {"expression": _EXPRESSION,
                "parameters": {"type": "array", "items": {"type": "string"}, "maxItems": 100,
                               "description": "Parameter names that will be supplied"}},
               ["expression"]),
    _operation("evaluate_expression", "read", "Evaluate a pressure formula at points (m); values in the formula's own unit (Pa)", {
        "expression": _EXPRESSION, "points": _POINTS, "parameters": _PARAMETERS,
        "time": _number("Case time t, s; needed only if the formula reads t")}, ["expression", "points"]),
    _operation("table_summary", "read", "Summarise a pressure table file: rows, cases, extent (m), pressure range",
               {**_TABLE, **_PAGE}, ["path", "key", "length_scale"]),
    _operation("table_interpolate", "read", "Map one case of a pressure table onto points (m); values in the file's unit", {
        **_TABLE, "points": _POINTS,
        "case": {"type": ["number", "string"], "description": "Case number, time or name; omit when key is 'none'"},
        "method": _text("nearest table point, or inverse-distance weighting", enum=["nearest", "idw"]),
        "neighbours": _integer("Points used by idw (required for idw only)", minimum=1, maximum=100),
        "max_distance": _number("Refuse a point with no table point within this distance, m; default no limit",
                                exclusiveMinimum=0),
        "interpolate_time": _flag("key 'time' only: interpolate linearly between table times; default false"),
    }, ["path", "key", "length_scale", "points", "method"]),
    _operation("wave_kinematics", "read", "Linear (Airy) regular wave: wave number, and elevation/velocity/acceleration at points", {
        "water_depth_m": _number("Water depth, m", exclusiveMinimum=0),
        "amplitude_m": _number("Wave amplitude (half the height), m", minimum=0),
        "omega_rad_s": _number("Angular frequency, rad/s", exclusiveMinimum=0),
        "direction_deg": _number("Propagation direction from +x, degrees; default 0"),
        "phase_rad": _number("Phase, rad: elevation = a cos(k d.xy - omega t + phase); default 0"),
        "gravity_m_s2": _number("m/s2, default 9.81", exclusiveMinimum=0),
        "points": {**_POINTS, "description": "World points, m, z up, z=0 still water, -depth <= z <= 0"},
        "time_s": _number("Time, s (required with points)"),
    }, ["water_depth_m", "amplitude_m", "omega_rad_s"]),
    _operation("jonswap", "read", "JONSWAP density (m2 s/rad) on given frequency bins, normalised to Hs^2/16 over the bins", {
        "significant_height_m": _number("Hs, m", minimum=0),
        "peak_period_s": _number("Tp, s", exclusiveMinimum=0),
        "gamma": _number("Peak enhancement factor, >= 1 (no default)", minimum=1),
        "omegas_rad_s": {**_POSITIVE_VALUES, "description": "Bin centre frequencies, rad/s, increasing"},
        "bandwidths_rad_s": {**_POSITIVE_VALUES, "description": "Bin widths, rad/s, one per frequency, no overlap"},
    }, ["significant_height_m", "peak_period_s", "gamma", "omegas_rad_s", "bandwidths_rad_s"]),
    _operation("morison_force", "read", "Morison force per metre (N/m) on a circular member from given kinematics", {
        "diameter_m": _number("Diameter, m", exclusiveMinimum=0),
        "drag_coefficient": _number("Cd", minimum=0),
        "added_mass_coefficient": _number("Ca (inertia coefficient is 1+Ca)", minimum=0),
        "primary_role": _text("morison_full: inertia and drag here; potential_flow: inertia from diffraction; none",
                              enum=["morison_full", "potential_flow", "none"]),
        "drag_correction": _flag("Add drag when the role is not morison_full; default false"),
        "buoyancy_owner": _text("Who supplies buoyancy; 'morison' adds it here (member fully wet)",
                                enum=["none", "morison", "potential_flow"]),
        "density_kg_m3": _number("Water density, kg/m3", exclusiveMinimum=0),
        "gravity_m_s2": _number("m/s2, default 9.81", exclusiveMinimum=0),
        "fluid_velocity_m_s": _vector("Fluid velocity [x,y,z], m/s"),
        "fluid_acceleration_m_s2": _vector("Fluid acceleration [x,y,z], m/s2"),
        "structure_velocity_m_s": _vector("Member velocity [x,y,z], m/s ([0,0,0] if fixed)"),
        "structure_acceleration_m_s2": _vector("Member acceleration [x,y,z], m/s2"),
        "axis": _vector("Unit vector along the member"),
    }, ["diameter_m", "drag_coefficient", "added_mass_coefficient", "primary_role", "buoyancy_owner",
        "density_kg_m3", "fluid_velocity_m_s", "fluid_acceleration_m_s2", "structure_velocity_m_s",
        "structure_acceleration_m_s2", "axis"]),
)


class _LoadsSession(_Session):
    def _do_check_expression(self, arguments):
        from .expressions import (BUILTIN_CONSTANTS, COORDINATE_NAMES, ExpressionError,
                                  check_expression, expression_names)

        text = arguments["expression"]
        try:
            check_expression(text)
        except ExpressionError as error:
            return {"valid": False, "error": str(error)}
        names = sorted(expression_names(text))
        known = {*COORDINATE_NAMES, "t", *BUILTIN_CONSTANTS, *arguments.get("parameters", ())}
        return {"valid": True, "names": names, "unknown_names": [name for name in names if name not in known]}

    def _do_evaluate_expression(self, arguments):
        from .case import CaseContext
        from .field import PressureField

        case = CaseContext(time=arguments.get("time"), parameters=arguments.get("parameters", {}))
        values = PressureField(expression=arguments["expression"]).evaluate(case, arguments["points"])
        return {"values": values.tolist(), "units": {"values": "the formula's own unit (ANY pressure: Pa)",
                                                     "points": "m"}}

    def _table(self, arguments, **settings):
        from .tables import PressureTable

        path = self._context["resolve_read"](arguments["path"])
        key = arguments["key"]
        return PressureTable.from_file(
            path, key=None if key == "none" else key, sheet=arguments.get("sheet"),
            columns=arguments.get("columns"), length_scale=arguments["length_scale"], **settings)

    def _do_table_summary(self, arguments):
        from .tables import read_table

        table = self._table(arguments)
        data = read_table(table)
        return {
            "rows": int(len(data.pressure)),
            "sha256": table.sha256,
            "min_m": data.points.min(axis=0).tolist(),
            "max_m": data.points.max(axis=0).tolist(),
            "pressure_min": float(data.pressure.min()),
            "pressure_max": float(data.pressure.max()),
            "pressure_unit": "as in the file (no conversion)",
            **_paged(data.distinct_keys(), arguments, "cases"),
        }

    def _do_table_interpolate(self, arguments):
        from .tables import _matching_rows, interpolate_table, read_table

        key, method = arguments["key"], arguments["method"]
        if (method == "idw") != ("neighbours" in arguments):
            raise Refusal("BAD_ARGUMENTS", "neighbours is required for idw and only for idw", path="$.neighbours")
        if (key == "none") == ("case" in arguments):
            raise Refusal("BAD_ARGUMENTS", "case is required unless key is 'none', and not allowed then", path="$.case")
        if key != "none" and isinstance(arguments["case"], str) != (key == "name"):
            raise Refusal("BAD_ARGUMENTS", f"case must be a {'string' if key == 'name' else 'number'}", path="$.case")
        settings = {name: arguments[name] for name in ("neighbours", "max_distance", "interpolate_time")
                    if name in arguments}
        table = self._table(arguments, method=method, **settings)
        if key in ("number", "time"):
            # The owner pools the rows of every stored value that matches to rounding.
            stored = read_table(table).keys
            found = sorted({float(item) for item in stored[_matching_rows(stored, float(arguments["case"]))]})
            if len(found) > 1:
                raise Refusal("AMBIGUOUS_CASE", f"the table holds {len(found)} {key} values that match the case "
                              "to rounding; their rows would be mixed", path="$.case",
                              details={"values": found[:10]})
        values = interpolate_table(table, arguments.get("case"), arguments["points"])
        return {"values": values.tolist(), "sha256": table.sha256,
                "max_distance_m": table.max_distance, "interpolate_time": table.interpolate_time,
                "units": {"values": "as in the file (no conversion)", "points": "m"}}

    def _do_wave_kinematics(self, arguments):
        import math

        from .marine import AiryComponent, AiryEnvironment

        used = {"direction_deg": 0.0, "phase_rad": 0.0, "gravity_m_s2": 9.81}
        used.update({key: arguments[key] for key in used if key in arguments})
        if ("points" in arguments) != ("time_s" in arguments):
            raise Refusal("BAD_ARGUMENTS", "give points and time_s together", path="$.time_s")
        omega = arguments["omega_rad_s"]
        component = AiryComponent(arguments["amplitude_m"], omega, used["direction_deg"], used["phase_rad"])
        sea = AiryEnvironment(arguments["water_depth_m"], (component,), gravity=used["gravity_m_s2"])
        k = sea.wave_numbers[0]
        result = {"wave_number_rad_m": k, "wavelength_m": math.tau / k, "period_s": math.tau / omega,
                  "used": {**used, "still_water_level_m": sea.still_water_level, "current": "none"}}
        if "points" in arguments:
            points, time = arguments["points"], arguments["time_s"]
            kinematics = sea.evaluate(points, time)
            result["elevation_m"] = sea.surface_elevation([point[:2] for point in points], time).tolist()
            result["velocity_m_s"] = kinematics.velocity.tolist()
            result["acceleration_m_s2"] = kinematics.acceleration.tolist()
        return result

    def _do_jonswap(self, arguments):
        from .sea_state import JonswapSpectrum

        spectrum = JonswapSpectrum(arguments["significant_height_m"], arguments["peak_period_s"], arguments["gamma"])
        bins = spectrum.discretize(arguments["omegas_rad_s"], arguments["bandwidths_rad_s"])
        return {"omegas_rad_s": list(bins.omegas), "density_m2_s_per_rad": list(bins.density_per_radian),
                "variance_m2": bins.variance,
                "used": {"sigma_low": spectrum.sigma_low, "sigma_high": spectrum.sigma_high},
                "normalisation": "variance over the given bins equals Hs^2/16; no tail is added"}

    def _do_morison_force(self, arguments):
        from .marine import HydrodynamicOwnership, MorisonSection, morison_force

        role = arguments["primary_role"]
        gravity = arguments.get("gravity_m_s2", 9.81)
        ownership = HydrodynamicOwnership(role, role == "potential_flow",
                                          arguments.get("drag_correction", False), arguments["buoyancy_owner"])
        section = MorisonSection(arguments["diameter_m"], arguments["drag_coefficient"],
                                 arguments["added_mass_coefficient"])
        force = morison_force(
            section, ownership, arguments["density_kg_m3"], arguments["fluid_velocity_m_s"],
            arguments["fluid_acceleration_m_s2"], arguments["structure_velocity_m_s"],
            arguments["structure_acceleration_m_s2"], arguments["axis"], gravity=gravity)
        return {"force_n_per_m": force.force.tolist(),
                "components_n_per_m": {name: value.tolist() for name, value in force.components.items()},
                "relative_drag_power_w_per_m": float(force.relative_drag_power),
                "used": {"gravity_m_s2": gravity, "drag_correction": ownership.drag_correction}}


class _Provider:
    contract = 1
    domain = "loads"
    summary = "Pressure formulas and tables, linear waves, JONSWAP and Morison loads (SI)"
    guide = (
        "SI units, z up, points in m. check_expression then evaluate_expression for pressure formulas. "
        "table_summary then table_interpolate for CSV/Excel pressure tables under the allowed root; table "
        "pressures keep the file's unit. wave_kinematics is linear Airy without current or stretching "
        "(valid bed to still water level). jonswap normalises over the bins you give. morison_force is per "
        "metre of circular member. Python pressure code cannot be run or trusted here."
    )
    operations = OPERATIONS

    def __init__(self):
        from . import __version__

        self.version = __version__

    def open(self, context):
        return _LoadsSession(context)


def provider():
    return _Provider()
