"""Smoke tests for the Streamlit dashboard (skipped if Streamlit is not installed)."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.mark.parametrize("page", ["Sales overview", "Revenue forecast", "Discount simulator"])
def test_page_renders_without_errors(page):
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
