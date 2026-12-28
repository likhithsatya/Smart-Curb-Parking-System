from streamlit.testing.v1 import AppTest


def test_dashboard_opens_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("CURB_DATA_DIR", str(tmp_path))
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Smart Curb Parking"
