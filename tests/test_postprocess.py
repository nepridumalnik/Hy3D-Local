"""Unit tests for scripts/postprocess.py pure logic (no Blender required)."""

import pytest

import postprocess as pp


def report_with(*steps):
    return {"fix_plan": [{"step": s, "checks": [f"{s}.check"]} for s in steps], "ok": False}


class TestFindBlender:
    def test_explicit_missing_raises(self, tmp_path):
        with pytest.raises(pp.ToolError):
            pp.find_blender(str(tmp_path / "nope"))

    def test_explicit_existing(self, tmp_path):
        fake = tmp_path / "blender"
        fake.write_text("")
        assert pp.find_blender(str(fake)) == str(fake)


class TestMarkerJson:
    def test_extracts_last_marker_line(self):
        stdout = (
            "Blender 5.2\n"
            'VALIDATION_RESULT {"ok": true, "first": 1}\n'
            'noise\n'
            'VALIDATION_RESULT {"ok": false, "first": 2}\n'
        )
        assert pp.marker_json(stdout, "VALIDATION_RESULT") == {"ok": False, "first": 2}

    def test_missing_marker(self):
        with pytest.raises(pp.ToolError, match="no X line"):
            pp.marker_json("nothing here", "X")

    def test_bad_json(self):
        with pytest.raises(pp.ToolError, match="bad Y json"):
            pp.marker_json("Y {broken", "Y")


class TestBuildPlan:
    def test_empty(self):
        assert pp.build_plan({"fix_plan": []}) == ([], False)

    def test_order_and_dedup(self):
        plan = report_with("unwrap", "normalize", "normalize")
        steps, unwrap = pp.build_plan(plan)
        assert steps == ["normalize"]
        assert unwrap is True

    def test_unwrap_folds_into_normalize(self):
        steps, unwrap = pp.build_plan(report_with("unwrap"))
        assert steps == ["normalize"] and unwrap

    def test_unwrap_with_remesh(self):
        steps, unwrap = pp.build_plan(report_with("normalize", "remesh", "unwrap"))
        assert steps == ["normalize", "remesh"] and unwrap

    def test_validator_fix_plan_is_ordered(self):
        # validator emits steps in STEP_ORDER, plan preserves it
        steps, _ = pp.build_plan(report_with("remesh", "normalize"))
        assert steps == ["remesh", "normalize"]  # build_plan keeps given order
