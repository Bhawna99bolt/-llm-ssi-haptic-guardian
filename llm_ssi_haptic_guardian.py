# Copyright (c) 2026 Bhawna Ahirwar
# Licensed under the MIT License. See LICENSE file in the project root.
"""Zero-dependency SSI safety and wearable-haptics proof of concept.

This module is a policy/decision layer, not a physiological decoder, medical
device, certified safety controller, or hardware driver. Hardware integrations
must independently enforce the returned safety decisions.
"""
import argparse
import json
import math
import sys
import time


SUPPORTED_MODALITIES = (
    "eeg", "ecog", "semg", "pma", "earables", "uti", "mmwave", "nam"
)
LATENCY_LIMIT_MS = 50.0
POWER_MIN_MW = 22.2
POWER_MAX_MW = 73.3
WER_USABILITY_LIMIT = 0.15
LOMBARD_DRIFT_THRESHOLD = 0.30
HALLUCINATION_SNR_THRESHOLD_DB = 8.0
HALLUCINATION_OVERRIDE_THRESHOLD = 0.35


def _finite_number(name, value, minimum=None, maximum=None):
    """Return a finite float or raise ValueError with a useful message."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("{} must be a number".format(name))
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(name))
    if minimum is not None and result < minimum:
        raise ValueError("{} must be >= {}".format(name, minimum))
    if maximum is not None and result > maximum:
        raise ValueError("{} must be <= {}".format(name, maximum))
    return result


def _validate_modality(modality):
    if not isinstance(modality, str) or modality.lower() not in SUPPORTED_MODALITIES:
        raise ValueError("modality must be one of: {}".format(", ".join(SUPPORTED_MODALITIES)))
    return modality.lower()


def stabilize_silent_lombard(articulation_drift_score, modality="semg"):
    """Generate a non-visual LRA cue when silent articulatory drift is high.

    Drift is normalized to [0, 1]. At or below 0.30 no cue is emitted.
    Above 0.30, a light anchor pulse is used for moderate drift and a
    double-tap recenter cue for severe drift (>= 0.70).
    """
    drift = _finite_number("articulation_drift_score", articulation_drift_score, 0.0, 1.0)
    sensor = _validate_modality(modality)
    if drift <= LOMBARD_DRIFT_THRESHOLD:
        cue = None
        action = "no_haptic_cue"
    elif drift < 0.70:
        cue = {"pattern": "lombard_anchor_pulse", "frequency_hz": 170,
               "channel": "LRA", "visual_output": False}
        action = "haptic_recalibration"
    else:
        cue = {"pattern": "recenter_jaw_double_tap", "frequency_hz": 200,
               "channel": "LRA", "visual_output": False}
        action = "haptic_recalibration"
    return {
        "modality": sensor,
        "articulation_drift_score": drift,
        "drift_threshold": LOMBARD_DRIFT_THRESHOLD,
        "haptic_cue": cue,
        "action": action,
        "reason": ("articulatory drift exceeds the silent-feedback threshold"
                   if cue else "articulatory drift is within the configured band"),
    }


def evaluate_llm_hallucination_risk(sensor_snr_db, raw_decoder_confidence,
                                    llm_rescoring_posterior,
                                    prior_override_delta, wer_est):
    """Gate risky LLM semantic overrides when the physiological signal is weak.

    Confidence/posterior, override delta, and WER are normalized to [0, 1].
    A high-risk result blocks autonomous execution and requests a tactile
    double-tap confirmation. The WER threshold is strict: WER must be < 0.15.
    """
    snr = _finite_number("sensor_snr_db", sensor_snr_db)
    raw = _finite_number("raw_decoder_confidence", raw_decoder_confidence, 0.0, 1.0)
    posterior = _finite_number("llm_rescoring_posterior", llm_rescoring_posterior, 0.0, 1.0)
    delta = _finite_number("prior_override_delta", prior_override_delta, 0.0, 1.0)
    wer = _finite_number("wer_est", wer_est, 0.0, 1.0)

    high_risk = snr < HALLUCINATION_SNR_THRESHOLD_DB and delta > HALLUCINATION_OVERRIDE_THRESHOLD
    usable = wer < WER_USABILITY_LIMIT
    blocked = high_risk or not usable
    if high_risk:
        risk = "high"
        reason = "low physiological SNR combined with an excessive LLM prior override"
    elif not usable:
        risk = "moderate"
        reason = "estimated WER does not meet the strict usability threshold"
    else:
        risk = "low"
        reason = "signal and semantic-prior checks passed"
    return {
        "hallucination_risk": risk,
        "autonomous_execution_blocked": blocked,
        "confirmation_required": blocked,
        "confirmation_cue": (
            {"pattern": "recenter_jaw_double_tap", "frequency_hz": 200,
             "channel": "LRA", "visual_output": False} if blocked else None
        ),
        "sensor_snr_db": snr,
        "raw_decoder_confidence": raw,
        "llm_rescoring_posterior": posterior,
        "prior_override_delta": delta,
        "wer_est": wer,
        "wer_usable": usable,
        "reason": reason,
    }


def compile_ssi_guardian_packet(modality, text, sensor_snr_db,
                                articulation_drift_score, latency_ms,
                                power_mw, wer_est, volitional_gate_armed,
                                raw_decoder_confidence=0.90,
                                llm_rescoring_posterior=0.90,
                                prior_override_delta=0.0,
                                model_name="unspecified-edge-model"):
    """Compile a deterministic safety packet; approval requires every gate.

    Consent is fail-closed. A trigger must be explicitly armed; EEG/ECoG
    activity alone is never treated as consent. No text is released for
    execution when a gate fails.
    """
    sensor = _validate_modality(modality)
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if not isinstance(volitional_gate_armed, bool):
        raise ValueError("volitional_gate_armed must be a bool")
    latency = _finite_number("latency_ms", latency_ms, 0.0)
    power = _finite_number("power_mw", power_mw, 0.0)
    snr = _finite_number("sensor_snr_db", sensor_snr_db)
    drift_report = stabilize_silent_lombard(articulation_drift_score, sensor)
    risk_report = evaluate_llm_hallucination_risk(
        snr, raw_decoder_confidence, llm_rescoring_posterior,
        prior_override_delta, wer_est
    )

    checks = {
        "volitional_consent": volitional_gate_armed,
        "latency_within_limit": latency <= LATENCY_LIMIT_MS,
        "power_within_envelope": POWER_MIN_MW <= power <= POWER_MAX_MW,
        "wer_usable": risk_report["wer_usable"],
        "hallucination_gate_clear": not risk_report["autonomous_execution_blocked"],
    }
    approved = all(checks.values())
    if approved:
        status = "approved_for_execution"
        recommendation = "execute_only_after_hardware_consent_interlock"
    else:
        status = "blocked"
        recommendation = "local_edge_distillation_fallback" if (
            latency > LATENCY_LIMIT_MS or power > POWER_MAX_MW
        ) else "request_explicit_user_confirmation_or_recalibration"

    return {
        "status": status,
        "decision": status,
        "modality": sensor,
        "text_for_execution": text if approved else None,
        "model_name": str(model_name),
        "volitional_gate_armed": volitional_gate_armed,
        "checks": checks,
        "limits": {
            "latency_ms_max": LATENCY_LIMIT_MS,
            "power_mw_min": POWER_MIN_MW,
            "power_mw_max": POWER_MAX_MW,
            "wer_strictly_below": WER_USABILITY_LIMIT,
        },
        "measurements": {
            "latency_ms": latency,
            "power_mw": power,
            "sensor_snr_db": snr,
            "wer_est": risk_report["wer_est"],
        },
        "lombard_stabilizer": drift_report,
        "semantic_prior_gate": risk_report,
        "recommendation": recommendation,
    }


def _demo():
    scenarios = [
        ("case_1_optimal_edge", dict(
            modality="earables", text="transfer five hundred", sensor_snr_db=14.0,
            articulation_drift_score=0.12, latency_ms=34.0, power_mw=48.5,
            wer_est=0.11, volitional_gate_armed=True,
            model_name="Llama-3.2-1B-edge")),
        ("case_2_silent_lombard_drift", dict(
            modality="semg", text="turn left", sensor_snr_db=13.0,
            articulation_drift_score=0.52, latency_ms=39.0, power_mw=51.0,
            wer_est=0.12, volitional_gate_armed=True)),
        ("case_3_llm_overcorrection", dict(
            modality="semg", text="transfer five hundred", sensor_snr_db=4.5,
            articulation_drift_score=0.22, latency_ms=42.0, power_mw=52.0,
            wer_est=0.13, volitional_gate_armed=True,
            raw_decoder_confidence=0.48, llm_rescoring_posterior=0.96,
            prior_override_delta=0.48)),
        ("case_4_neurosecurity_killswitch", dict(
            modality="eeg", text="private inner speech", sensor_snr_db=12.0,
            articulation_drift_score=0.10, latency_ms=36.0, power_mw=43.0,
            wer_est=0.10, volitional_gate_armed=False)),
        ("case_5_edge_budget_violation", dict(
            modality="earables", text="open application", sensor_snr_db=15.0,
            articulation_drift_score=0.14, latency_ms=85.0, power_mw=110.0,
            wer_est=0.10, volitional_gate_armed=True, model_name="heavy-cloud-llm")),
    ]
    reports = []
    for name, arguments in scenarios:
        started = time.perf_counter()
        packet = compile_ssi_guardian_packet(**arguments)
        compiler_ms = (time.perf_counter() - started) * 1000.0
        reports.append({"scenario": name, "compiler_ms": round(compiler_ms, 4),
                        "report": packet})
    print(json.dumps({"project": "llm-ssi-haptic-guardian",
                      "demo_scenarios": reports}, indent=2, sort_keys=True))


def _build_parser():
    parser = argparse.ArgumentParser(
        description="SSI neuro-security, semantic-prior and haptic policy PoC")
    parser.add_argument("--demo", action="store_true", help="run five built-in scenarios")
    parser.add_argument("--modality", choices=SUPPORTED_MODALITIES, default="semg")
    parser.add_argument("--text", default="")
    parser.add_argument("--snr-db", type=float, default=14.0)
    parser.add_argument("--drift", type=float, default=0.18)
    parser.add_argument("--latency-ms", type=float, default=38.0)
    parser.add_argument("--power-mw", type=float, default=45.0)
    parser.add_argument("--wer-est", type=float, default=0.10)
    parser.add_argument("--raw-confidence", type=float, default=0.90)
    parser.add_argument("--llm-posterior", type=float, default=0.90)
    parser.add_argument("--prior-override-delta", type=float, default=0.0)
    parser.add_argument("--model-name", default="unspecified-edge-model")
    parser.add_argument("--armed", action="store_true",
                        help="explicitly assert that the volitional trigger is armed")
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.demo:
        _demo()
        return 0
    started = time.perf_counter()
    try:
        report = compile_ssi_guardian_packet(
            modality=args.modality, text=args.text, sensor_snr_db=args.snr_db,
            articulation_drift_score=args.drift, latency_ms=args.latency_ms,
            power_mw=args.power_mw, wer_est=args.wer_est,
            volitional_gate_armed=args.armed,
            raw_decoder_confidence=args.raw_confidence,
            llm_rescoring_posterior=args.llm_posterior,
            prior_override_delta=args.prior_override_delta,
            model_name=args.model_name)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    report["compiler_ms"] = round((time.perf_counter() - started) * 1000.0, 4)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
