"""Start a Streamlit page, so ``uv run app`` replaces the long ``streamlit run`` command."""

import sys
from pathlib import Path

from streamlit.web import cli as streamlit_cli

APP_FILE = Path(__file__).with_name("streamlit_app.py")


def launch(app_file: Path) -> None:
    """Same as ``streamlit run <app file> [extra args]``.

    Extra command line args such as ``--server.port 8502`` are passed through.
    """
    sys.argv = ["streamlit", "run", str(app_file), *sys.argv[1:]]
    sys.exit(streamlit_cli.main())


def main() -> None:
    launch(APP_FILE)
