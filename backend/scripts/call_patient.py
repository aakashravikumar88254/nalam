"""Start a real outbound check-in call through Exotel (costs Exotel credits + Sarvam credits).

  PYTHONPATH=. uv run python scripts/call_patient.py                    # demo: rings DEMO_CALLER_PHONE as Lakshmi
  PYTHONPATH=. uv run python scripts/call_patient.py --hotline          # rings you, but runs the hotline conversation
  PYTHONPATH=. uv run python scripts/call_patient.py --dial +91XXXXXXXXXX --patient +919000000101

The bot must be running with Exotel:  uv run --extra s2s python -m app.voice.bot -t exotel   (plus a tunnel to port 7860)
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere: backend/ is the root

from app.config import settings  # noqa: E402
from app.telephony.exotel import start_call  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dial", default=settings.demo_caller_phone, help="real number to ring (default DEMO_CALLER_PHONE)")
    ap.add_argument("--patient", default=settings.voice_test_patient_phone, help="patient record to use (phone in our DB)")
    ap.add_argument("--hotline", action="store_true", help="run the hotline conversation (patient asks questions)")
    args = ap.parse_args()
    if not args.dial:
        raise SystemExit("Set DEMO_CALLER_PHONE in .env or pass --dial")
    sid = await start_call(args.dial, args.patient, "inbound" if args.hotline else "outbound")
    print(f"Calling ...{args.dial[-4:]} ({'hotline' if args.hotline else 'check-in'}) - Exotel call id {sid}")


asyncio.run(main())
