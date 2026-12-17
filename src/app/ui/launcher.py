"""Start the Streamlit app, so ``uv run app`` replaces the long ``streamlit run`` command."""

import sys
from pathlib import Path

from streamlit.web import cli as streamlit_cli

APP_FILE = Path(__file__).with_name("streamlit_app.py")


def main() -> None:
    # Same as `streamlit run <app file> [extra args]`; extra args such as
    # `--server.port 8502` are passed through.
    sys.argv = ["streamlit", "run", str(APP_FILE), *sys.argv[1:]]
    sys.exit(streamlit_cli.main())
