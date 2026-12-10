"""LensCam backend: serves the web app and runs the CrewAI Lens crew."""

import os

# CrewAI sends anonymous telemetry and traces by default. LensCam turns both off
# so a clicked photo's details never leave the server except to Gemini and search.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
