# Robot Arm UI

A desktop application for loading a 6-DOF robot arm, moving its joints in 3D, reading the tool pose, and managing the robot's MoveIt 2 setup. It is built for ROS 2 Jazzy on Ubuntu 24.04 (WSL2 works).

The app works **on its own, without ROS**, using built-in maths (the *Local* backend). When ROS 2 and MoveIt 2 are installed, it can also start and stop MoveIt from inside the app. The arm can **follow a running MoveIt** (it copies the robot's `/joint_states`). MoveIt can also answer the forward and inverse kinematics (backend *MoveIt*). Planning and execution through MoveIt are the next stages and are not built yet.

![status](https://img.shields.io/badge/status-work%20in%20progress-orange)
![tests](https://img.shields.io/badge/tests-159%20passing-brightgreen)

![Robot Arm UI with the UR5e loaded and the MoveIt panel running](docs/images/app-screenshot.png)

## What works today

| Area | What it does |
|---|---|
| **3D viewer** | Floor grid, origin axes, six camera views (isometric, front, back, left, right, top). Load meshes with a units check (mm / m) that warns about wrong sizes and holes in the mesh. |
| **Robot file manager** | Opens URDF, Xacro and XML robot files. Resolves ROS packages (`package://...`). Checks the robot and reports problems in plain words: missing limits, disconnected parts, missing meshes, wrong joint count, odd sizes. Recent robots, drag and drop. |
| **Scene tree** | Robot, its movable joints, other joints, links, and loaded objects. Select an item to see its details. |
| **Joint sliders and tool pose** | One slider and number box per movable joint, held inside the limits from the robot file. Shows the tool pose (position, roll/pitch/yaw, quaternion) in the base frame, with a choice of tool frame and a warning near gimbal lock. Zero pose button. |
| **Backend interface** | One interface for pose, inverse kinematics and planning. *Local* works now: forward kinematics, a damped-least-squares IK solver, and a smooth joint-to-joint planner that respects speed limits. *MoveIt* is a placeholder until the ROS link is built. |
| **MoveIt panel** | Finds MoveIt config packages in `ros_ws/src` and checks them against the loaded robot (see below). Start and Stop MoveIt from the app, with a live colour-coded log and hints for known errors. |
| **Keyboard teleop** | Drive the arm with the keyboard. *Joint mode*: keys 1-9 pick a joint, A / D (or Left / Right) turn it. *Tool mode* (M key): W S A D Q E move the hand along the base or tool axes, U O I K J L turn it. The joint values come from the backend's inverse kinematics, so a better IK later is used automatically. Joint limits are never passed; at the edge of reach the arm stops and says why. + / - change the speed, H goes to the zero pose, Space (or the STOP button) freezes everything. Keys held down move the arm smoothly; typing in a number box never moves it. |
| **Follow robot** | *Follow robot (/joint_states)* in the toolbar makes the 3D arm copy the joint angles of the running MoveIt (or any robot publishing `/joint_states`). It switches on by itself when MoveIt started from the app is ready. The sliders then only show the angles. The status bar shows *ROS link: Live, 50 Hz*, *Waiting...* or *No joint data for 3 s*. Needs ROS 2 loaded in the terminal the app is started from. |
| **Own MoveIt config** | `ros_ws/src/ur5e_moveit_config`, made with the MoveIt Setup Assistant for the UR5e. It plans and executes on a simulated robot (`ros2 launch ur5e_moveit_config demo.launch.py`). It is the template for the lab robot. |

### What the MoveIt readiness checks look for

ROS 2 and MoveIt installed, the config package built, config files edited after the last build, planning group matches the loaded robot, every movable joint in a group, kinematics solver set, **acceleration limits set** (a common reason for "plans but will not move"), a controller for every joint, MoveIt already running in another terminal.

## Status of the task list

| # | Step | State |
|---|---|---|
| 1 | Confirm ROS version, robot and WSL2 with supervisors | open |
| 2 | Install WSL2, ROS 2 Jazzy, MoveIt 2 | done |
| 3 | Python environment next to ROS | done |
| 4 | App shell and 3D view | done |
| 5 | Robot file manager | done |
| 6 | Joint sliders and tool pose | done |
| 7 | Backend interface (Local now, MoveIt later) | done |
| 8 | MoveIt config with the Setup Assistant | done |
| 9 | File manager knows MoveIt (checks, Start/Stop, log) | done |
| 10 | ROS link: the arm follows `/joint_states` | done (tested with a fake ROS; check once on the real one, see below) |
| 11 | Forward/inverse kinematics through MoveIt services | done (tested with fake services; check once on the real MoveIt, see below) |
| 12 | Plan and preview a movement (no execution) | next |
| 13 | Cartesian path through waypoints | planned |
| 14 | Execute on the simulated controller with status and Stop | planned |
| 15 | Collision objects in the planning scene | planned |
| 16 | Save/load project, error dialogs, README, demo | planned |

## Setup

Tested on Ubuntu 24.04 in WSL2, ROS 2 Jazzy, Python 3.12. The ROS parts need Linux; the Local backend and the viewer do not need ROS.

**1. System packages** (ROS 2 Jazzy itself is installed first, following the official ROS 2 Jazzy instructions):

```bash
sudo apt update
sudo apt install -y ros-jazzy-moveit ros-jazzy-ur-robot-driver ros-jazzy-ur-moveit-config \
    ros-jazzy-ros2controlcli python3-colcon-common-extensions libxcb-cursor0
```

**2. Python environment.** It uses `--system-site-packages` so it can see the ROS Python packages:

```bash
git clone https://github.com/dikshajangam26/robot-arm-ui.git robo_arm_ui
cd robo_arm_ui
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Library versions are pinned in `requirements.txt` so everyone on the team has the same ones.

**3. Shell settings** (add to `~/.bashrc`):

```bash
source /opt/ros/jazzy/setup.bash
export QT_QPA_PLATFORM=xcb
```

**4. Build the MoveIt config package** (needed once, and after editing its files without `--symlink-install`):

```bash
cd ros_ws
colcon build --symlink-install
cd ..
```

## Run

```bash
source .venv/bin/activate
python -m ui
```

Then: **File > Open robot...** and choose the UR5e from ROS: `/opt/ros/jazzy/share/ur_description/urdf/ur.urdf.xacro` with the arguments `name:=ur ur_type:=ur5e`.

In the MoveIt panel at the bottom, the checklist should show your package and all ticks. **Start MoveIt** opens RViz with a simulated arm; drag the orange ball and press *Plan & Execute*.

## Try the ROS link

1. Open a new terminal (ROS must be loaded: `source /opt/ros/jazzy/setup.bash`, which `~/.bashrc` should do) and start the app: `python -m ui`.
2. Open the UR5e (see Run above). In the MoveIt panel press **Start MoveIt**. When it says *Running - ready to plan*, the toolbar button *Follow robot (/joint_states)* switches on and the status bar shows *ROS link: Live*.
3. In RViz drag the orange ball and press *Plan & Execute*. The arm in this app moves the same way.
4. If the status says *Waiting for /joint_states*, check in another terminal: `ros2 topic hz /joint_states`. If that prints nothing, MoveIt is not publishing yet.

The link uses its own ROS connection (a separate node called `robot_arm_ui_joint_states`) and only listens; it never sends anything to the robot.

## Try the MoveIt kinematics

1. Do the steps of *Try the ROS link* first (MoveIt started from the app, UR5e open).
2. A moment after MoveIt is ready the status bar says *MoveIt kinematics are ready*, and **MoveIt** is no longer greyed out in the **Backend** drop-down in the toolbar. (If it stays grey, check in another terminal: `ros2 service list | grep compute_`. You should see `/compute_fk` and `/compute_ik`.)
3. Choose **Backend: MoveIt**. The tool position in the Joints panel now comes from MoveIt's `/compute_fk`. In the Keyboard teleop tab, tool mode (M) asks MoveIt's `/compute_ik` for each step.
4. Switch back to **Local** at any time. If MoveIt stops or crashes, the app returns to Local by itself and says so.

The app asks for poses in the robot's base frame and picks the planning group from the config's `.srdf` file (the group that moves most of the robot's joints). The link uses its own node, `robot_arm_ui_moveit_services`. It needs the `ros-jazzy-moveit-msgs` package, which comes with `ros-jazzy-moveit`.

## Keyboard teleop

The **Keyboard teleop** tab (right side, next to Properties) is on as soon as a robot is loaded. Click once in the 3D view so the window has the keyboard, then:

| Key | Joint mode | Tool mode |
|---|---|---|
| 1-9 | choose the joint (the chosen joint is orange in the slider list) | same, and switches to joint mode |
| A / D, Left / Right | selected joint - / + | A / D move the hand left / right |
| W / S, E / Q | not used | forward / back, up / down |
| U O, I K, J L | not used | roll, pitch, yaw |
| M | switch joint mode / tool mode | |
| + / - | faster / slower | |
| H | zero pose | |
| Space or Esc, STOP button | freeze / continue | |

Tool mode asks the backend for inverse kinematics 40 times a second, starting from the current pose. If the answer would swing the arm to a different pose (near a singularity) or the hand would leave the arm's reach, the arm stays put and the status line says so. While **Follow robot** is on, the keys are switched off, because the arm then copies the real or simulated robot. The keys only move the arm in this app; sending them to the robot through MoveIt is a later step.

## Tests

```bash
python -m pytest -q
```

159 tests. Six extra ones run only when the UR robot files (`ros-jazzy-ur-description`) are installed, and compare our kinematics against Universal Robots' published numbers. The tests include real-process checks of Start/Stop and a check that no ROS program is left running afterwards.

## Project layout

```
core/
  teleop.py     what each key does and how far the arm moves (no Qt)
  model/        robot and mesh loading, pose maths
  kinematics/   Jacobian and inverse kinematics (Local backend)
  backend/      the interface, Local backend, MoveIt backend (kinematics through /compute_fk and /compute_ik)
  ros/          reads /joint_states and calls MoveIt's /compute_fk and /compute_ik (rclpy); no Qt
  moveit/       readiness checks, config finder, launch command, log hints (no Qt, no ROS needed)
ui/             main window, 3D viewport, joint panel, MoveIt panel, ROS link controller, teleop panel
tools/          helper scripts (test mesh generator)
tests/          automated tests
ros_ws/src/     MoveIt config package(s)
docs/           project documents
```

Conventions: Z up, metres, radians, quaternions as x, y, z, w; roll/pitch/yaw follow the ROS convention (fixed axes x, y, z).

## Known limits

- The Local planner and IK are simple first versions. The Local planner does **not** check for collisions.
- Keyboard teleop moves the arm in the app only; it does not command the robot or MoveIt yet. Tool mode uses our simple Local IK (the same solver as the Local backend), so near singular poses it stops instead of finding a way round.
- The MoveIt backend only does kinematics so far (planning is Steps 12 to 14). It was tested against fake MoveIt services; do the check in *Try the MoveIt kinematics* once on the real MoveIt. Each pose readout is a service call, so it can be slower than the Local backend.
- The ROS link only reads joint angles. It was tested against a fake ROS (no ROS in the test machine); do the check in *Try the ROS link* once on the real one. Planning and executing through MoveIt come in Steps 11 to 14.
- If the robot file has joints the topic does not publish, those joints keep their last value and the status says so.
- Windows and macOS without WSL: the viewer and Local backend should run, but MoveIt features are disabled. Only Ubuntu 24.04 (including WSL2) has been tested.
- In WSL the controllers print harmless timing warnings; the app hides them by default.

## Notes for MoveIt config packages

If planning succeeds but the arm does not move, check `config/joint_limits.yaml`: every joint needs `has_acceleration_limits: true` and a `max_acceleration` above 0. The Setup Assistant writes `false` and `0` for robots whose URDF has no acceleration limits (this includes the UR5e). The MoveIt panel flags this before you start.
