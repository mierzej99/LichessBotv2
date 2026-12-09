from unittest.mock import MagicMock

from lichessbot._run import run


def test_run():
    run(MagicMock())
