"""The MCP provider, called directly and through the conformance check."""

from __future__ import annotations

import inspect
import json
import math

import pytest

import anyloads
from anyloads import field, mcp_provider, usercode
from anyloads.mcp_provider import provider

TARGET = "anyloads.mcp_provider:provider"


@pytest.fixture
def call(tmp_path):
    session = provider().open({"resolve_read": lambda path: tmp_path / path})
    yield lambda name, **arguments: session.call(name, arguments)
    session.close()


def test_conforms() -> None:
    pytest.importorskip("anyxmcp")
    from anyxmcp.check import check_target

    assert check_target("loads", TARGET) == []


def test_expression(call) -> None:
    result = call("evaluate_expression", expression="rho*g*max(0, draft - z)",
                  points=[[0, 0, 1.0], [0, 0, 5.0]], parameters={"rho": 1000.0, "draft": 3.0})
    assert result["values"] == pytest.approx([1000 * 9.80665 * 2, 0.0])
    direct = anyloads.evaluate_expression("x + t", {"x": 2.0, "t": 3.0}, size=1)
    assert call("evaluate_expression", expression="x + t", points=[[2, 0, 0]], time=3)["values"] == direct.tolist()
    checked = call("check_expression", expression="rho*z + q", parameters=["rho"])
    assert checked["valid"] and checked["unknown_names"] == ["q"]
    assert call("check_expression", expression="__import__('os')")["valid"] is False


def test_table(call, tmp_path) -> None:
    (tmp_path / "p.csv").write_text("case,x,y,z,pressure\n1,0,0,0,10\n1,1000,0,0,20\n2,0,0,0,30\n")
    summary = call("table_summary", path="p.csv", key="number", length_scale=0.001, limit=1, offset=1)
    assert summary["rows"] == 3 and summary["total"] == 2 and summary["cases"] == [2.0]
    assert summary["max_m"] == [1.0, 0.0, 0.0]
    result = call("table_interpolate", path="p.csv", key="number", length_scale=0.001, case=1,
                  method="idw", neighbours=2, points=[[0.5, 0, 0]])
    assert result["values"] == pytest.approx([15.0])
    with pytest.raises(anyloads.PressureTableError, match="no rows"):
        call("table_interpolate", path="p.csv", key="number", length_scale=1, case=7, method="nearest",
             points=[[0, 0, 0]])


def test_wave_jonswap_morison(call) -> None:
    wave = call("wave_kinematics", water_depth_m=1000.0, amplitude_m=1.0, omega_rad_s=1.0,
                points=[[0, 0, 0]], time_s=0.0)
    # Deep water: k = omega^2/g; at the crest u = a omega, az = -a omega^2.
    assert wave["wave_number_rad_m"] == pytest.approx(1 / 9.81)
    assert wave["velocity_m_s"][0] == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)
    assert wave["acceleration_m_s2"][0][2] == pytest.approx(-1.0)
    assert wave["elevation_m"] == [1.0] and wave["used"]["gravity_m_s2"] == 9.81

    sea = call("jonswap", significant_height_m=4.0, peak_period_s=10.0, gamma=3.3,
               omegas_rad_s=[0.5, 0.7, 0.9], bandwidths_rad_s=[0.2, 0.2, 0.2])
    assert sea["variance_m2"] == pytest.approx(1.0)
    direct = anyloads.JonswapSpectrum(4.0, 10.0, 3.3).discretize([0.5, 0.7, 0.9], [0.2] * 3)
    assert sea["density_m2_s_per_rad"] == list(direct.density_per_radian)

    zero = [0, 0, 0]
    force = call("morison_force", diameter_m=1.0, drag_coefficient=1.0, added_mass_coefficient=1.0,
                 primary_role="morison_full", buoyancy_owner="none", density_kg_m3=1000.0,
                 fluid_velocity_m_s=[2, 0, 0], fluid_acceleration_m_s2=[1, 0, 0],
                 structure_velocity_m_s=zero, structure_acceleration_m_s2=zero, axis=[0, 0, 1])
    # 0.5 rho Cd D u^2 + rho (1 + Ca) A a
    assert force["force_n_per_m"][0] == pytest.approx(2000.0 + 2000.0 * math.pi / 4)


@pytest.mark.parametrize("name, arguments, code", [
    ("evaluate_expression", {"expression": "1", "points": [[0, 0, 0]], "code": "x"}, "BAD_ARGUMENTS"),
    ("evaluate_expression", {"expression": "1", "points": [[True, 0, 0]]}, "BAD_ARGUMENTS"),
    ("table_interpolate", {"path": "p", "key": "none", "length_scale": 1, "method": "idw",
                           "points": [[0, 0, 0]]}, "BAD_ARGUMENTS"),
])
def test_refusals(call, name, arguments, code) -> None:
    with pytest.raises(ValueError) as caught:
        call(name, **arguments)
    assert caught.value.code == code


def test_python_pressure_code_is_not_reachable(call, tmp_path, monkeypatch) -> None:
    store = tmp_path / "trusted_code.json"
    monkeypatch.setenv("ANYLOADS_TRUSTED_CODE_FILE", str(store))

    def forbidden(*args, **kwargs):
        raise AssertionError("pressure code was reached")

    for module, name in ((usercode, "run_pressure_code"), (usercode, "trust_code"), (usercode, "check_code"),
                         (field, "run_pressure_code"), (field, "check_code")):
        monkeypatch.setattr(module, name, forbidden)

    # No operation accepts code or a stored field that could carry it.
    schemas = json.dumps([operation["input_schema"] for operation in provider().operations])
    for word in ('"code"', "code_vectorized", "trust_code", '"field"'):
        assert word not in schemas
    source = inspect.getsource(mcp_provider)
    for word in ("run_pressure_code", "trust_code", "usercode", "from_dict", "code="):
        assert word not in source
    assert call("evaluate_expression", expression="x", points=[[1, 0, 0]])["values"] == [1.0]
    for text in ("__import__('os')", "open('a')", "(lambda: 1)()", "x.__class__"):
        with pytest.raises(anyloads.ExpressionError):
            call("evaluate_expression", expression=text, points=[[0, 0, 0]])
    for extra in ({"code": "def pressure(case,x,y,z): return 1"}, {"trust_code": True}):
        with pytest.raises(ValueError, match="unknown field"):
            call("evaluate_expression", expression="1", points=[[0, 0, 0]], **extra)
    assert not store.exists()


def test_column_selector_type_is_not_confused_by_the_cache(call, tmp_path) -> None:
    (tmp_path / "p.csv").write_text("alternate,case,x,y,z,0\n25,1,0,0,0,100\n")
    given = {"path": "p.csv", "key": "number", "length_scale": 1, "method": "nearest", "points": [[0, 0, 0]]}
    with pytest.raises(anyloads.PressureTableError, match="no rows"):
        call("table_interpolate", **given, columns={"pressure": 0}, case=2)
    assert call("table_interpolate", **given, columns={"pressure": "0"}, case=1)["values"] == [100.0]


@pytest.mark.parametrize("key", ["time", "number"])
def test_a_case_that_matches_two_stored_values_is_refused(call, tmp_path, key) -> None:
    (tmp_path / "p.csv").write_text("time,x,y,z,pressure\n0.1,0,0,0,10\n0.1000000005,0,0,0,90\n")
    with pytest.raises(ValueError) as caught:
        call("table_interpolate", path="p.csv", key=key, columns={"key": "time"}, length_scale=1,
             case=0.1000000005, method="nearest", points=[[0, 0, 0]])
    assert caught.value.code == "AMBIGUOUS_CASE"


def test_negative_column_position_is_refused(call, tmp_path) -> None:
    (tmp_path / "p.csv").write_text("x,y,z,pressure,temperature\n0,0,0,100,25\n")
    with pytest.raises(ValueError) as caught:
        call("table_interpolate", path="p.csv", key="none", length_scale=1, method="nearest",
             columns={"pressure": -1}, points=[[0, 0, 0]])
    assert caught.value.code == "BAD_ARGUMENTS"
