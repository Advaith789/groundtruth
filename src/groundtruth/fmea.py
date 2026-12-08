"""The plant's failure-mode knowledge base (FMEA).

Built from the DEV split only (scripts/derive_fmea.py prints the numbers), the
way a reliability engineer writes one from plant history. The test split was
never used. The agent reads it as its "manual"; the rule checks use the same
data.

Dev-split evidence (median z of the last-24h sensor mean vs the machine's
30-day baseline, single-component failures):

            volt   rotate  pressure  vibration    n
    comp1   1.24    0.08    -0.04     -0.04      125
    comp2  -0.05   -1.37    -0.04     -0.10      162
    comp3  -0.04   -0.01     2.03     -0.05       88
    comp4  -0.07    0.09    -0.07      1.71      103
    normal -0.02    0.04    -0.04     -0.05      210
"""

FMEA = {
    "comp1": {
        "error_codes": ["error1"],
        "sensor": "volt",
        "direction": "up",
        "signature": "voltage mean rises above the 30-day baseline (median z about +1.2)",
    },
    "comp2": {
        "error_codes": ["error2", "error3"],
        "sensor": "rotate",
        "direction": "down",
        "signature": "rotation mean falls below the 30-day baseline (median z about -1.4)",
    },
    "comp3": {
        "error_codes": ["error4"],
        "sensor": "pressure",
        "direction": "up",
        "signature": "pressure mean rises above the 30-day baseline (median z about +2.0)",
    },
    "comp4": {
        "error_codes": ["error5"],
        "sensor": "vibration",
        "direction": "up",
        "signature": "vibration mean rises above the 30-day baseline (median z about +1.7)",
    },
}

# A shift is "notable" at |z| >= this. Normal windows sit near 0.
NOTABLE_Z = 0.75


def as_manual() -> str:
    lines = ["Failure-mode manual (from this plant's maintenance history):"]
    for comp, f in FMEA.items():
        lines.append(f"- {comp}: error codes {', '.join(f['error_codes'])}; "
                     f"sensor signature: {f['signature']}.")
    lines.append(f"- Normal operation: all sensor means stay within about |z| < {NOTABLE_Z} "
                 "of the 30-day baseline and no component-specific error codes appear.")
    lines.append("- Several components can fail at the same time.")
    return "\n".join(lines)
