"""Shared test set-up."""
import pytest


@pytest.fixture(scope="session", autouse=True)
def _private_settings(tmp_path_factory):
    """Keep the tests away from the real saved settings (recent robots, chosen MoveIt package, window size)."""
    try:
        from PySide6 import QtCore
    except ImportError:  # the Qt tests are skipped without PySide6 anyway
        yield
        return
    folder = tmp_path_factory.mktemp("qt-settings")
    for fmt in (QtCore.QSettings.Format.NativeFormat, QtCore.QSettings.Format.IniFormat):
        QtCore.QSettings.setPath(fmt, QtCore.QSettings.Scope.UserScope, str(folder))
    yield
