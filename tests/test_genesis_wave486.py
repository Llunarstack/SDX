"""Genesis wave 486: db_to_lin."""

from __future__ import annotations

from utils.audio.db_to_lin import db_to_lin, lin_to_db


def test_db_to_lin():
    assert abs(db_to_lin(0.0) - 1.0) < 1e-12
    assert abs(lin_to_db(1.0) - 0.0) < 1e-12
