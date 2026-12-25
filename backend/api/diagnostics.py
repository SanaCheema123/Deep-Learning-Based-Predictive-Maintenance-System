from __future__ import annotations


def public_component_errors(errors: dict[str, str]) -> dict[str, str]:
    """Map private exception text to stable public readiness codes."""
    result = {}
    for component in errors:
        if component == "uncertainty_calibration":
            code = "calibration_unavailable"
        elif component.endswith("_preprocessor"):
            code = "preprocessor_unavailable"
        else:
            code = "model_unavailable"
        result[component] = code
    return result
