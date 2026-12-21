"""Connects a joint-state source to the window: polls it ~30 times a second and tells the window what changed."""
from __future__ import annotations

from PySide6 import QtCore

from core.ros.joint_state_link import (LinkError, LinkMonitor, RclpyJointStateSource)

POLL_MS = 33


class RosLinkController(QtCore.QObject):
    jointsReceived = QtCore.Signal(dict)       # {joint name: value} for the robot's movable joints
    statusChanged = QtCore.Signal(str, str)    # (state, text): "off", "waiting", "live", "stale"

    def __init__(self, source_factory=RclpyJointStateSource, parent=None) -> None:
        super().__init__(parent)
        self._factory = source_factory
        self._source = None
        self._monitor: LinkMonitor | None = None
        self._joints: list[str] = []
        self._last_count = 0
        self._last_status = ("off", "")
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self.poll)

    @property
    def running(self) -> bool:
        return self._source is not None

    def start(self, joint_names) -> None:
        """Raises LinkError (with a message for the person) when ROS is not available."""
        self.stop()
        source = self._factory()
        source.start()
        self._source = source
        self._joints = list(joint_names)
        self._monitor = LinkMonitor(self._joints)
        self._last_count = 0
        self._timer.start()
        self.poll()

    def stop(self) -> None:
        self._timer.stop()
        if self._source is not None:
            try:
                self._source.stop()
            finally:
                self._source = None
        self._monitor = None
        self._emit_status("off", "")

    def poll(self) -> None:
        if self._source is None or self._monitor is None:
            return
        snap = self._source.latest()
        if snap is not None and snap.count != self._last_count:
            self._last_count = snap.count
            wanted = {n: v for n, v in snap.positions.items() if n in self._joints}
            if wanted:
                self.jointsReceived.emit(wanted)
        status = self._monitor.check(snap)
        self._emit_status(status.state, status.text)

    def _emit_status(self, state: str, text: str) -> None:
        if (state, text) != self._last_status:
            self._last_status = (state, text)
            self.statusChanged.emit(state, text)


__all__ = ["RosLinkController", "LinkError"]
