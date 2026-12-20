import os
import sys
import sysconfig

print("Python", sys.version.split()[0], "| free-threaded:", bool(sysconfig.get_config_var("Py_GIL_DISABLED")))

try:
    import rclpy
    from sensor_msgs.msg import Imu, JointState
    from moveit_msgs.srv import GetPositionIK

    Imu()  # builds numpy arrays inside the message: tests ROS + numpy together
    JointState()
    GetPositionIK.Request()
    print("ROS 2 : rclpy + sensor_msgs + moveit_msgs OK")
except Exception as err:
    print("ROS 2 : PROBLEM ->", type(err).__name__, err)

import numpy, scipy, trimesh, shapely, yourdfpy, xacrodoc, pyvista, PySide6

print("Libs  : numpy", numpy.__version__, "| pyvista", pyvista.__version__, "| PySide6", PySide6.__version__)

from PySide6 import QtCore, QtWidgets
from pyvistaqt import QtInteractor

app = QtWidgets.QApplication([])
win = QtWidgets.QMainWindow()
win.setWindowTitle("Step 3 check - you should see a sphere (closes by itself)")
plotter = QtInteractor(win)
win.setCentralWidget(plotter)
plotter.add_mesh(pyvista.Sphere(), show_edges=True)
plotter.add_axes()
win.resize(640, 480)
win.show()
QtCore.QTimer.singleShot(int(os.environ.get("CHECK_SECONDS", "6")) * 1000, app.quit)
app.exec()
plotter.close()
print("3D    : window opened and closed OK")
