"""Start the app:  python -m ui   (optionally followed by mesh files to open)"""
import sys

from PySide6 import QtWidgets

from ui.main_window import MainWindow


def main() -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    for path in sys.argv[1:]:
        window.load_mesh_file(path)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
