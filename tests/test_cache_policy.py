import json

from src.cache import is_cacheable_result


def _valid_generation_json():
    return json.dumps(
        {
            "document_type": "NDA",
            "overall_compliance_score": 82,
            "discrepancies": [],
            "missing_critical_clauses": [],
            "is_compliant": True,
        }
    )


def test_cache_policy_rejects_degraded_generation_marker():
    result = {
        "generation": _valid_generation_json(),
        "_generation_degraded": True,
    }

    ok, reason = is_cacheable_result(result, min_quality=0.4)

    assert ok is False
    assert reason == "generation_marked_degraded"


def test_cache_policy_rejects_low_quality_evaluation_score():
    result = {
        "generation": _valid_generation_json(),
        "_evaluation": {"scores": {"overall_quality": 0.2}},
    }

    ok, reason = is_cacheable_result(result, min_quality=0.4)

    assert ok is False
    assert reason.startswith("overall_quality_below_threshold")


def test_cache_policy_accepts_valid_result():
    result = {
        "generation": _valid_generation_json(),
        "_evaluation": {"scores": {"overall_quality": 0.9}},
    }

    ok, reason = is_cacheable_result(result, min_quality=0.4)

    assert ok is True
    assert reason == "ok"
