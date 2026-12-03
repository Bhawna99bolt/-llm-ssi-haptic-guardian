# Copyright (c) 2026 Bhawna Ahirwar
# Licensed under the MIT License. See LICENSE file in the project root.
"""Comprehensive standard-library tests for llm_ssi_haptic_guardian."""
import unittest

import llm_ssi_haptic_guardian as guardian


class LombardStabilizerTests(unittest.TestCase):
    def test_no_cue_at_threshold(self):
        result = guardian.stabilize_silent_lombard(0.30, "semg")
        self.assertIsNone(result["haptic_cue"])
        self.assertEqual(result["action"], "no_haptic_cue")

    def test_anchor_pulse_above_threshold(self):
        result = guardian.stabilize_silent_lombard(0.52, "semg")
        self.assertEqual(result["haptic_cue"]["pattern"], "lombard_anchor_pulse")
        self.assertEqual(result["haptic_cue"]["frequency_hz"], 170)
        self.assertFalse(result["haptic_cue"]["visual_output"])

    def test_severe_drift_uses_double_tap(self):
        result = guardian.stabilize_silent_lombard(0.70, "pma")
        self.assertEqual(result["haptic_cue"]["pattern"], "recenter_jaw_double_tap")
        self.assertEqual(result["haptic_cue"]["frequency_hz"], 200)

    def test_all_modalities_supported(self):
        for modality in guardian.SUPPORTED_MODALITIES:
            self.assertEqual(guardian.stabilize_silent_lombard(0.0, modality)["modality"], modality)

    def test_invalid_drift_and_modality(self):
        for value in (-0.01, 1.01, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                guardian.stabilize_silent_lombard(value)
        with self.assertRaises(ValueError):
            guardian.stabilize_silent_lombard(0.2, "audio")


class SemanticPriorGateTests(unittest.TestCase):
    def test_clean_signal_is_low_risk(self):
        result = guardian.evaluate_llm_hallucination_risk(12, .9, .91, .1, .10)
        self.assertEqual(result["hallucination_risk"], "low")
        self.assertFalse(result["autonomous_execution_blocked"])

    def test_low_snr_and_large_override_blocks(self):
        result = guardian.evaluate_llm_hallucination_risk(4.5, .48, .96, .48, .13)
        self.assertEqual(result["hallucination_risk"], "high")
        self.assertTrue(result["autonomous_execution_blocked"])
        self.assertEqual(result["confirmation_cue"]["pattern"], "recenter_jaw_double_tap")

    def test_snr_and_override_boundaries_are_strict(self):
        result = guardian.evaluate_llm_hallucination_risk(8.0, .8, .9, .35, .1)
        self.assertEqual(result["hallucination_risk"], "low")

    def test_wer_threshold_is_strict(self):
        self.assertFalse(guardian.evaluate_llm_hallucination_risk(
            12, .9, .9, .1, .15)["wer_usable"])
        self.assertTrue(guardian.evaluate_llm_hallucination_risk(
            12, .9, .9, .1, .1499)["wer_usable"])

    def test_invalid_probability_values(self):
        for value in (-.1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                guardian.evaluate_llm_hallucination_risk(12, value, .9, .1, .1)


class PacketCompilerTests(unittest.TestCase):
    def valid_arguments(self):
        return dict(modality="earables", text="transfer five hundred",
                    sensor_snr_db=14, articulation_drift_score=.18,
                    latency_ms=34, power_mw=48.5, wer_est=.11,
                    volitional_gate_armed=True)

    def test_optimal_packet_approved_and_text_released(self):
        packet = guardian.compile_ssi_guardian_packet(**self.valid_arguments())
        self.assertEqual(packet["status"], "approved_for_execution")
        self.assertEqual(packet["text_for_execution"], "transfer five hundred")
        self.assertTrue(all(packet["checks"].values()))

    def test_disarmed_gate_blocks_and_suppresses_text(self):
        args = self.valid_arguments()
        args["volitional_gate_armed"] = False
        packet = guardian.compile_ssi_guardian_packet(**args)
        self.assertEqual(packet["status"], "blocked")
        self.assertIsNone(packet["text_for_execution"])
        self.assertFalse(packet["checks"]["volitional_consent"])

    def test_latency_boundary_inclusive(self):
        args = self.valid_arguments()
        args["latency_ms"] = 50.0
        self.assertEqual(guardian.compile_ssi_guardian_packet(**args)["status"],
                         "approved_for_execution")

    def test_latency_violation_recommends_edge_fallback(self):
        args = self.valid_arguments()
        args["latency_ms"] = 50.01
        packet = guardian.compile_ssi_guardian_packet(**args)
        self.assertEqual(packet["status"], "blocked")
        self.assertEqual(packet["recommendation"], "local_edge_distillation_fallback")

    def test_power_envelope_boundaries_inclusive(self):
        for power in (22.2, 73.3):
            args = self.valid_arguments()
            args["power_mw"] = power
            self.assertEqual(guardian.compile_ssi_guardian_packet(**args)["status"],
                             "approved_for_execution")

    def test_power_outside_envelope_blocks(self):
        for power in (22.19, 73.31):
            args = self.valid_arguments()
            args["power_mw"] = power
            self.assertEqual(guardian.compile_ssi_guardian_packet(**args)["status"], "blocked")

    def test_hallucination_risk_blocks_packet(self):
        args = self.valid_arguments()
        args.update(sensor_snr_db=4.5, raw_decoder_confidence=.48,
                    llm_rescoring_posterior=.96, prior_override_delta=.48)
        packet = guardian.compile_ssi_guardian_packet(**args)
        self.assertIsNone(packet["text_for_execution"])
        self.assertFalse(packet["checks"]["hallucination_gate_clear"])

    def test_wer_at_limit_blocks_packet(self):
        args = self.valid_arguments()
        args["wer_est"] = .15
        self.assertEqual(guardian.compile_ssi_guardian_packet(**args)["status"], "blocked")

    def test_eeg_does_not_imply_consent(self):
        args = self.valid_arguments()
        args.update(modality="eeg", volitional_gate_armed=False)
        packet = guardian.compile_ssi_guardian_packet(**args)
        self.assertFalse(packet["checks"]["volitional_consent"])
        self.assertIsNone(packet["text_for_execution"])

    def test_input_validation(self):
        cases = [
            ("modality", "audio"), ("text", None),
            ("sensor_snr_db", float("nan")),
            ("articulation_drift_score", 1.2),
            ("latency_ms", -1), ("power_mw", float("inf")),
            ("wer_est", -0.1), ("volitional_gate_armed", 1),
            ("raw_decoder_confidence", 2.0),
            ("llm_rescoring_posterior", -0.1),
            ("prior_override_delta", 1.5),
        ]
        for key, value in cases:
            args = self.valid_arguments()
            args[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                guardian.compile_ssi_guardian_packet(**args)

    def test_empty_text_is_valid_but_not_modified(self):
        args = self.valid_arguments()
        args["text"] = ""
        packet = guardian.compile_ssi_guardian_packet(**args)
        self.assertEqual(packet["text_for_execution"], "")

    def test_model_name_is_stringified(self):
        args = self.valid_arguments()
        args["model_name"] = 123
        self.assertEqual(guardian.compile_ssi_guardian_packet(**args)["model_name"], "123")


if __name__ == "__main__":
    unittest.main()
