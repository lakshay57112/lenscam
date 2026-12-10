"""Run the Lens crew on one image from the command line, with your own Gemini key.

    GEMINI_API_KEY=... python scripts/try_lens.py photo.jpg [detector-label]

Prints the Lens card as JSON, plus each agent's note. Handy for checking the crew
before deploying.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402,F401  (turns CrewAI telemetry off)
from app.config import Settings  # noqa: E402
from app.lens.images import clean_label, prepare_image  # noqa: E402
from app.main import default_runner  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    settings = Settings()
    if settings.demo_mode:
        sys.exit("Set GEMINI_API_KEY first (and GEMINI_MODEL if you want a different model).")
    image = prepare_image(Path(sys.argv[1]).read_bytes(), settings.max_upload_bytes)
    label = clean_label(sys.argv[2]) if len(sys.argv) > 2 else None
    start = time.time()
    resp = default_runner(settings)(image, label, None)
    for step in resp.steps:
        print(f"\n[{step.agent}] {step.summary}")
    print(f"\n{resp.model_dump_json(indent=2, exclude={'steps'})}")
    print(f"\nDone in {time.time() - start:.1f}s with {settings.gemini_model}.")


if __name__ == "__main__":
    main()
