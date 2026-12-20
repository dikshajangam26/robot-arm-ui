# \# Robot Arm UI

# 

# A desktop application for loading a 6-DOF robot arm, moving its joints in 3D, reading the tool pose, and managing the robot's MoveIt 2 setup. It is built for ROS 2 Jazzy on Ubuntu 24.04 (WSL2 works).

# 

# The app works \*\*on its own, without ROS\*\*, using built-in maths (the \*Local\* backend). When ROS 2 and MoveIt 2 are installed, it can also start and stop MoveIt from inside the app. Live connection to MoveIt (the arm following the robot, planning, execution) is the next stage and is not built yet.

# 

# !\[status](https://img.shields.io/badge/status-work%20in%20progress-orange)

# !\[tests](https://img.shields.io/badge/tests-90%20passing-brightgreen)

# 

# !\[Robot Arm UI with the UR5e loaded and the MoveIt panel running](docs/images/app-screenshot.png)

# 

# \## What works today

# 

# | Area | What it does |

# |---|---|

# | \*\*3D viewer\*\* | Floor grid, origin axes, six camera views (isometric, front, back, left, right, top). Load meshes with a units check (mm / m) that warns about wrong sizes and holes in the mesh. |

# | \*\*Robot file manager\*\* | Opens URDF, Xacro and XML robot files. Resolves ROS packages (`package://...`). Checks the robot and reports problems in plain words: missing limits, disconnected parts, missing meshes, wrong joint count, odd sizes. Recent robots, drag and drop. |

# | \*\*Scene tree\*\* | Robot, its movable joints, other joints, links, and loaded objects. Select an item to see its details. |

# | \*\*Joint sliders and tool pose\*\* | One slider and number box per movable joint, held inside the limits from the robot file. Shows the tool pose (position, roll/pitch/yaw, quaternion) in the base frame, with a choice of tool frame and a warning near gimbal lock. Zero pose button. |

# | \*\*Backend interface\*\* | One interface for pose, inverse kinematics and planning. \*Local\* works now: forward kinematics, a damped-least-squares IK solver, and a smooth joint-to-joint planner that respects speed limits. \*MoveIt\* is a placeholder until the ROS link is built. |

# | \*\*MoveIt panel\*\* | Finds MoveIt config packages in `ros\_ws/src` and checks them against the loaded robot (see below). Start and Stop MoveIt from the app, with a live colour-coded log and hints for known errors. |

# | \*\*Own MoveIt config\*\* | `ros\_ws/src/ur5e\_moveit\_config`, made with the MoveIt Setup Assistant for the UR5e. It plans and executes on a simulated robot (`ros2 launch ur5e\_moveit\_config demo.launch.py`). It is the template for the lab robot. |

# 

# \### What the MoveIt readiness checks look for

# 

# ROS 2 and MoveIt installed, the config package built, config files edited after the last build, planning group matches the loaded robot, every movable joint in a group, kinematics solver set, \*\*acceleration limits set\*\* (a common reason for "plans but will not move"), a controller for every joint, MoveIt already running in another terminal.

# 

# \## Status of the task list

# 

# | # | Step | State |

# |---|---|---|

# | 1 | Confirm ROS version, robot and WSL2 with supervisors | open |

# | 2 | Install WSL2, ROS 2 Jazzy, MoveIt 2 | done |

# | 3 | Python environment next to ROS | done |

# | 4 | App shell and 3D view | done |

# | 5 | Robot file manager | done |

# | 6 | Joint sliders and tool pose | done |

# | 7 | Backend interface (Local now, MoveIt later) | done |

# | 8 | MoveIt config with the Setup Assistant | done |

# | 9 | File manager knows MoveIt (checks, Start/Stop, log) | done |

# | 10 | ROS link: the arm follows `/joint\_states` | next |

# | 11 | Forward/inverse kinematics through MoveIt services | planned |

# | 12 | Plan and preview a movement (no execution) | planned |

# | 13 | Cartesian path through waypoints | planned |

# | 14 | Execute on the simulated controller with status and Stop | planned |

# | 15 | Collision objects in the planning scene | planned |

# | 16 | Save/load project, error dialogs, README, demo | planned |

# 

# \## Setup

# 

# Tested on Ubuntu 24.04 in WSL2, ROS 2 Jazzy, Python 3.12. The ROS parts need Linux; the Local backend and the viewer do not need ROS.

# 

# \*\*1. System packages\*\* (ROS 2 Jazzy itself is installed first, following the official ROS 2 Jazzy instructions):

# 

# ```bash

# sudo apt update

# sudo apt install -y ros-jazzy-moveit ros-jazzy-ur-robot-driver ros-jazzy-ur-moveit-config \\

# &#x20;   ros-jazzy-ros2controlcli python3-colcon-common-extensions libxcb-cursor0

# ```

# 

# \*\*2. Python environment.\*\* It uses `--system-site-packages` so it can see the ROS Python packages:

# 

# ```bash

# git clone https://github.com/dikshajangam26/robot-arm-ui.git robo\_arm\_ui

# cd robo\_arm\_ui

# python3 -m venv --system-site-packages .venv

# source .venv/bin/activate

# pip install -r requirements.txt

# ```

# 

# Library versions are pinned in `requirements.txt` so everyone on the team has the same ones.

# 

# \*\*3. Shell settings\*\* (add to `\~/.bashrc`):

# 

# ```bash

# source /opt/ros/jazzy/setup.bash

# export QT\_QPA\_PLATFORM=xcb

# ```

# 

# \*\*4. Build the MoveIt config package\*\* (needed once, and after editing its files without `--symlink-install`):

# 

# ```bash

# cd ros\_ws

# colcon build --symlink-install

# cd ..

# ```

# 

# \## Run

# 

# ```bash

# source .venv/bin/activate

# python -m ui

# ```

# 

# Then: \*\*File > Open robot...\*\* and choose the UR5e from ROS: `/opt/ros/jazzy/share/ur\_description/urdf/ur.urdf.xacro` with the arguments `name:=ur ur\_type:=ur5e`.

# 

# In the MoveIt panel at the bottom, the checklist should show your package and all ticks. \*\*Start MoveIt\*\* opens RViz with a simulated arm; drag the orange ball and press \*Plan \& Execute\*.

# 

# \## Tests

# 

# ```bash

# python -m pytest -q

# ```

# 

# 90 tests. Six extra ones run only when the UR robot files (`ros-jazzy-ur-description`) are installed, and compare our kinematics against Universal Robots' published numbers. The tests include real-process checks of Start/Stop and a check that no ROS program is left running afterwards.

# 

# \## Project layout

# 

# ```

# core/

# &#x20; model/        robot and mesh loading, pose maths

# &#x20; kinematics/   Jacobian and inverse kinematics (Local backend)

# &#x20; backend/      the interface, Local backend, MoveIt placeholder

# &#x20; moveit/       readiness checks, config finder, launch command, log hints (no Qt, no ROS needed)

# ui/             main window, 3D viewport, joint panel, MoveIt panel

# tools/          helper scripts (test mesh generator)

# tests/          automated tests

# ros\_ws/src/     MoveIt config package(s)

# docs/           project documents

# ```

# 

# Conventions: Z up, metres, radians, quaternions as x, y, z, w; roll/pitch/yaw follow the ROS convention (fixed axes x, y, z).

# 

# \## Known limits

# 

# \- The Local planner and IK are simple first versions. The Local planner does \*\*not\*\* check for collisions.

# \- The app does not yet connect to a running MoveIt, so its 3D robot does not follow RViz. That is Step 10.

# \- Windows and macOS without WSL: the viewer and Local backend should run, but MoveIt features are disabled. Only Ubuntu 24.04 (including WSL2) has been tested.

# \- In WSL the controllers print harmless timing warnings; the app hides them by default.

# 

# \## Notes for MoveIt config packages

# 

# If planning succeeds but the arm does not move, check `config/joint\_limits.yaml`: every joint needs `has\_acceleration\_limits: true` and a `max\_acceleration` above 0. The Setup Assistant writes `false` and `0` for robots whose URDF has no acceleration limits (this includes the UR5e). The MoveIt panel flags this before you start.

