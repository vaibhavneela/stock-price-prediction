import sys

from streamlit.testing.v1 import AppTest

from stock_prediction import data
from stock_prediction.__main__ import main


def test_app_runs(monkeypatch):
    monkeypatch.setattr(data, "download", lambda *args: data.synthetic(400))
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    assert len(app.metric) == 3
    app.selectbox[0].select("Lasso (price)").run()
    assert not app.exception


def test_cli_saves_results(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["stock_prediction", "--demo", "--output", str(tmp_path)])
    main()
    assert "Forecast" in capsys.readouterr().out
    assert len(list(tmp_path.glob("*.png"))) == 4
    assert len(list(tmp_path.glob("*.csv"))) == 4
