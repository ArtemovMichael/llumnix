"""Step latency model fitted to the KT1 LLaMA-7B FP16 measurements on A10."""

_STEP_COEFFICIENTS = {
    "prefill": (13.09, 0.20783, 0.00000899),
    "decode": (30.17, 0.14361, 0.001103),
}


def step_time_ms(phase: str, new_tokens: int, attention_pairs: int | float) -> float:
    a, b, d = _STEP_COEFFICIENTS[phase]
    return a + b * new_tokens + d * attention_pairs
