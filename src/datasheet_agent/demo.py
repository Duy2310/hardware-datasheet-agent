"""A small built-in demo datasheet for a made-up part, plus a tiny PDF writer.

`datasheet-agent --demo` loads it, so the tool can be tried with no PDFs at hand.
The DM1117 does not exist; its numbers are illustrative only.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

DEMO_TITLE = "DM1117-demo-datasheet.pdf"

DEMO_PAGES = [
    """DM1117 800-mA Low-Dropout Linear Regulator
FICTIONAL DEMO DATASHEET - NOT A REAL PART - FOR TRYING THE TOOL ONLY

1 Features
- Output current up to 800 mA
- Dropout voltage 1.1 V typical at 800 mA
- Fixed 3.3 V output (DM1117-3.3) and adjustable version (DM1117-ADJ)
- Output voltage accuracy +/-1% at 25 deg C, +/-2% over temperature
- Current limit and thermal shutdown protection
- Packages: SOT-223 (3 pins + tab) and TO-252

2 Description
The DM1117 is a positive low-dropout regulator for 5 V to 3.3 V conversion
on microcontroller boards. It needs a 10 uF tantalum or aluminum output
capacitor for stability.

3 Pin Configuration (SOT-223, top view)
Pin 1  GND/ADJ  Ground for fixed versions; adjust input for DM1117-ADJ
Pin 2  VOUT     Regulated output. The tab is internally connected to VOUT.
Pin 3  VIN      Input supply
Tab    VOUT     Connected to pin 2. Do not connect the tab to ground.""",
    """4 Absolute Maximum Ratings
Stresses beyond these ratings may cause permanent damage.
Input voltage VIN                      -0.3 V to 15 V
Operating junction temperature TJ      -40 to 125 deg C
Storage temperature                    -65 to 150 deg C
ESD, human body model                  2 kV

5 Recommended Operating Conditions
Input voltage VIN                      4.5 V to 12 V
Output current IOUT                    0 to 800 mA
Junction temperature TJ                0 to 125 deg C

6 Electrical Characteristics
TJ = 25 deg C, VIN = 5 V, COUT = 10 uF, unless otherwise noted.
Output voltage VOUT (DM1117-3.3)   IOUT = 10 mA          3.267  3.300  3.333 V
Line regulation   VIN = 4.75 V to 12 V, IOUT = 10 mA     0.2 % max
Load regulation   IOUT = 10 mA to 800 mA                 0.4 % max
Dropout voltage   IOUT = 100 mA                          1.00 V typ  1.10 V max
Dropout voltage   IOUT = 800 mA                          1.10 V typ  1.30 V max
Current limit     VIN - VOUT = 5 V                       900 mA min  1500 mA max
Quiescent current (GND pin)  VIN = 12 V                  5 mA typ  10 mA max
Thermal shutdown temperature                             165 deg C typ
Thermal resistance, junction to ambient (SOT-223)        90 deg C/W""",
    """7 Application Information
7.1 Input capacitor
Place a 10 uF ceramic or tantalum capacitor within 1 cm of VIN and GND.

7.2 Output capacitor and stability
The DM1117 needs at least 10 uF on VOUT with an ESR between 0.1 and 10 ohm.
A ceramic-only output capacitor (ESR below 0.1 ohm) can make the output
oscillate at 50 kHz to 500 kHz. If you use ceramic capacitors, add a 1 ohm
resistor in series with the output capacitor or use a tantalum capacitor.

7.3 Power dissipation
PD = (VIN - VOUT) x IOUT. With VIN = 5 V, VOUT = 3.3 V and IOUT = 500 mA,
PD = 0.85 W, which raises TJ by about 77 deg C in SOT-223 without extra copper.
Use at least 1 square inch of copper on the tab for loads above 300 mA.

8 Troubleshooting
- Output is low or drops under load: check that VIN - VOUT is above the
  dropout voltage (1.3 V max at 800 mA). A 5 V USB supply that sags to 4.4 V
  will not give a regulated 3.3 V at full load.
- Output oscillates or the MCU resets randomly: check the output capacitor
  type and ESR (section 7.2).
- Output turns off and on when hot: thermal shutdown at 165 deg C. Reduce
  dissipation or add copper area.""",
]


def write_pdf(pages: list[str], path: Path) -> Path:
    """Write a simple text-only PDF (Helvetica, one text page per string)."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = []
    n = len(pages)
    # 1: catalog, 2: pages, 3: font, then (page, content) pairs.
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    for i, text in enumerate(pages):
        lines = ["BT /F1 9 Tf 11 TL 50 760 Td"]
        lines += [f"({esc(line)}) Tj T*" for line in text.splitlines()]
        lines.append("ET")
        stream = "\n".join(lines).encode("cp1252", errors="replace")  # WinAnsiEncoding
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % num + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))
    return path


def demo_datasheet_path() -> Path:
    """Write the demo datasheet to a temporary folder and return its path."""
    folder = Path(tempfile.gettempdir()) / "datasheet-agent-demo"
    folder.mkdir(exist_ok=True)
    return write_pdf(DEMO_PAGES, folder / DEMO_TITLE)
