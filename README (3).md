# LLM-SSI Haptic Guardian

A zero-dependency Python 3.8+ companion Proof of Concept for silent-speech
interface (SSI) safety policy, semantic-prior risk gating, and non-visual
wearable haptic feedback.

**Status:** research PoC / reference implementation. It is not a physiological
signal decoder, an LLM runtime, a medical device, a certified safety controller,
or a production hardware driver. No sensor is read and no actuator is driven.

## Files

- `llm_ssi_haptic_guardian.py` — policy functions, packet compiler, JSON CLI.
- `test_llm_ssi_haptic_guardian.py` — standard-library `unittest` coverage.
- `README.md` — this document.

## Requirements

- Python 3.8 or newer.
- No third-party packages and no installation step.
- The runtime imports only Python standard-library modules.

## Quick start

Run the five deterministic scenarios:

```bash
python llm_ssi_haptic_guardian.py --demo
```

Compile one packet:

```bash
python llm_ssi_haptic_guardian.py --modality semg --text "transfer five hundred" --snr-db 14.0 --drift 0.18 --latency-ms 38 --power-mw 45 --armed
```

The `--armed` flag is an explicit simulation input. Without it, the consent
gate remains disarmed and the packet is blocked.

Run tests:

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

## Policy contract

The configured constants are explicit and centralized in the module:

| Constraint | Policy |
|---|---:|
| End-to-end latency | `latency_ms <= 50.0` |
| Wearable power | `22.2 <= power_mw <= 73.3` |
| Functional WER usability | `wer_est < 0.15` |
| Silent Lombard drift cue | `articulation_drift_score > 0.30` |
| Low-SNR risk boundary | `sensor_snr_db < 8.0` |
| Excessive LLM prior override | `prior_override_delta > 0.35` |

Supported NMA-continuum modality labels: `eeg`, `ecog`, `semg`, `pma`,
`earables`, `uti`, `mmwave`, and `nam`.

These values are treated as the project’s configured research thresholds.
They are not guarantees of device performance or universal clinical limits.
Confirm exact page/table wording and units against the cited paper version
before using these values in a publication or compliance claim.

## Modules and behavior

### 1. Closed-loop haptic stabilizer

`stabilize_silent_lombard(articulation_drift_score, modality="semg")`

- Accepts normalized drift in `[0.0, 1.0]`.
- At or below `0.30`, emits no cue.
- Above `0.30` and below `0.70`, emits a non-visual LRA
  `lombard_anchor_pulse` at `170 Hz`.
- At or above `0.70`, emits `recenter_jaw_double_tap` at `200 Hz`.
- Returns a structured decision; it does not energize an actuator.

The two cue patterns are policy labels for a downstream haptic controller.
Pulse duration, amplitude, waveform, duty cycle, skin-contact limits, and
actuator calibration must be designed and validated for the actual wearable.

### 2. Anti-hallucination semantic-prior gate

`evaluate_llm_hallucination_risk(sensor_snr_db, raw_decoder_confidence,
llm_rescoring_posterior, prior_override_delta, wer_est)`

A high-risk override is flagged when both conditions hold:

- `sensor_snr_db < 8.0`
- `prior_override_delta > 0.35`

High risk blocks autonomous execution and requests a haptic confirmation cue.
Independently, `wer_est` must be strictly less than `0.15`; exactly `0.15`
does not pass. Confidence and posterior are reported for auditability. This
PoC accepts the override delta as an input; it does not derive or authenticate
that value from model logits.

### 3. Neuro-security consent and edge-budget compiler

`compile_ssi_guardian_packet(...)` returns a JSON-serializable packet.
Approval requires all checks to pass:

1. `volitional_gate_armed is True`.
2. `latency_ms <= 50.0`.
3. `22.2 <= power_mw <= 73.3`.
4. `wer_est < 0.15`.
5. The semantic-prior gate is clear.

The execution text is set to `null` when blocked. An EEG/ECoG modality is
never interpreted as consent: the caller must provide the separate explicit
boolean trigger state. If latency or power exceeds the configured ceiling,
the recommendation is `local_edge_distillation_fallback`.

This compiler is an application-level policy check, not a hardware-level
interlock. A real deployment must place consent enforcement in an independent,
fail-safe device controller and ensure that no network, logging, model, or
downstream component can bypass it.

## Demo scenarios

`--demo` emits one JSON document containing five reports and measured
`compiler_ms` values:

1. **Optimal edge path:** earables, Llama-3.2-1B-edge, 34 ms, 48.5 mW,
   WER 0.11, consent armed; expected approval.
2. **Silent Lombard drift:** sEMG drift 0.52; expected 170 Hz anchor pulse.
3. **LLM over-correction:** SNR 4.5 dB and prior override 0.48; expected
   high-risk block and double-tap confirmation.
4. **Neuro-security kill-switch:** EEG with consent disarmed; expected block.
5. **Edge budget violation:** 85 ms and 110 mW; expected block and local
   edge-distillation fallback recommendation.

`compiler_ms` measures only the local Python policy compilation time on the
host running the demo. It is not end-to-end SSI latency and must not be
compared directly with the 50 ms system budget.

## API examples

```python
from llm_ssi_haptic_guardian import (
    stabilize_silent_lombard,
    evaluate_llm_hallucination_risk,
    compile_ssi_guardian_packet,
)

haptic = stabilize_silent_lombard(0.52, "semg")
risk = evaluate_llm_hallucination_risk(4.5, 0.48, 0.96, 0.48, 0.13)

packet = compile_ssi_guardian_packet(
    modality="earables",
    text="transfer five hundred",
    sensor_snr_db=14.0,
    articulation_drift_score=0.18,
    latency_ms=38.0,
    power_mw=45.0,
    wer_est=0.11,
    volitional_gate_armed=True,
    model_name="Llama-3.2-1B-edge",
)
```

All numeric inputs are checked for type, finiteness, and applicable bounds.
Booleans are rejected where numeric values are expected. Invalid API input
raises `ValueError`; invalid CLI input prints a JSON error to stderr and exits
with status 2.

## Safety, privacy, and deployment limitations

- Do not connect this PoC directly to an actuator, clinical workflow, or
  command-execution system.
- Treat biosignals and decoded text as highly sensitive personal data.
  Minimize collection, retain nothing by default, and obtain informed,
  revocable consent for each deployment context.
- The volitional gate must be implemented independently of decoder output.
  Model confidence, inferred intent, EEG activity, or a prior user session
  must never arm it implicitly.
- Haptic amplitude, pulse duration, frequency tolerance, thermal behavior,
  battery behavior, skin safety, and accessibility need hardware-specific
  validation and user testing.
- Evaluate false accepts, false rejects, demographic and speaker variability,
  sensor displacement, fatigue, motion artifacts, adversarial inputs, and
  model-update regressions.
- WER estimates must come from a defined evaluation protocol and representative
  held-out data. A scalar supplied by a caller is not a measured WER.
- Threat-model model supply chain, firmware, debug ports, telemetry, pairing,
  replay, side channels, and physical access. Consider signed firmware,
  authenticated commands, rate limits, secure boot, and independent emergency
  stop circuitry.
- The demo's named model is a label only; no model weights or network calls are
  included.

## Research framing and citation

This repository is an engineering companion PoC inspired by the taxonomy and
open research themes of:

Kele Xu, Yifan Wang, Ming Feng, Qisheng Xu, Wuyang Chen, Yutao Dou, Cheng Yang,
and Huaimin Wang. “Silent Speech Interfaces in the Era of Large Language
Models: A Comprehensive Taxonomy and Systematic Review.” arXiv:2603.11877v1,
2026. https://arxiv.org/abs/2603.11877

The paper record identifies the preprint as submitted 12 March 2026. The
thresholds and modality names above are encoded as requested project
configuration; independently verify exact section, page, table, and benchmark
attribution against the version you cite. The haptic stabilizer and consent
compiler are proposed PoC mechanisms, not claims that the paper specifies
those implementations.

## License

The source files carry the requested copyright notice and refer to the MIT
License. Add the canonical MIT `LICENSE` text to the repository root before
distribution; this three-file deliverable intentionally does not create a
fourth file.
