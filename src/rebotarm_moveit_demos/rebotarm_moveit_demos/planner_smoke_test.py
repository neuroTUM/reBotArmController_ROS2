"""Smoke test: plan the same goals with each planner through move_group (plan only, no execution).

Run while demo.launch.py (or hardware.launch.py) is up:
    ros2 run rebotarm_moveit_demos planner_smoke_test                  # all planners, all goals
    ros2 run rebotarm_moveit_demos planner_smoke_test RRTConnect PTP   # only these planners
    ros2 run rebotarm_moveit_demos planner_smoke_test STOMP --goal small
    ros2 run rebotarm_moveit_demos planner_smoke_test --list           # show the planner names
Planner names are the planner_id values in PLANNERS; case does not matter.
"""

import argparse
import math
import sys

import rclpy
from rclpy.utilities import remove_ros_args
from moveit_msgs.msg import Constraints, JointConstraint, MotionPlanRequest, PositionConstraint, OrientationConstraint
from moveit_msgs.srv import GetMotionPlan, GetPositionFK
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

GROUP = "arm"
TIP = "gripper_tcp"
JOINTS = [f"joint{i}" for i in range(1, 7)]

# Every plan starts here, not at home: at home joint2 and joint3 sit at their limit with the
# arm stretched out, a singular pose where Pilz LIN finds no IK along the straight line.
START = [0.0, -0.6, -0.6, 0.0, 0.3, 0.0]

# Joint-space goals [rad]. joint2 and joint3 only go from -3.14 to 0.
GOALS = {
    "small": [0.3, -0.4, -0.4, 0.0, 0.2, 0.0],
    "large": [1.5, -0.8, -1.0, 0.5, 0.4, 0.3],
}

# (pipeline_id, planner_id). The pipelines must be loaded in demo.launch.py / hardware.launch.py.
PLANNERS = [
    ("ompl", "RRTConnect"),
    ("ompl", "RRTstar"),
    ("ompl", "PRMstar"),
    ("ompl", "BiTRRT"),
    ("ompl", "AnytimePathShortening"),
    ("pilz_industrial_motion_planner", "PTP"),
    ("pilz_industrial_motion_planner", "LIN"),
    ("chomp", "CHOMP"),
    ("stomp", "STOMP"),
]

# Time budget per plan [s]. RRTstar and PRMstar always use all of it.
PLANNING_TIME = 5.0


def joint_goal(values):
    c = Constraints()
    for name, v in zip(JOINTS, values):
        c.joint_constraints.append(
            JointConstraint(joint_name=name, position=v, tolerance_above=1e-4, tolerance_below=1e-4, weight=1.0)
        )
    return c


def pose_goal(pose_stamped):
    """Pose goal as position + orientation constraints, the form Pilz LIN expects."""
    c = Constraints()
    box = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[1e-4])
    pc = PositionConstraint(header=pose_stamped.header, link_name=TIP, weight=1.0)
    pc.constraint_region.primitives.append(box)
    pc.constraint_region.primitive_poses.append(pose_stamped.pose)
    oc = OrientationConstraint(
        header=pose_stamped.header,
        link_name=TIP,
        orientation=pose_stamped.pose.orientation,
        absolute_x_axis_tolerance=1e-3,
        absolute_y_axis_tolerance=1e-3,
        absolute_z_axis_tolerance=1e-3,
        weight=1.0,
    )
    c.position_constraints.append(pc)
    c.orientation_constraints.append(oc)
    return c


def joint_path_length(traj):
    pts = traj.joint_trajectory.points
    return sum(
        math.sqrt(sum((b - a) ** 2 for a, b in zip(p.positions, q.positions))) for p, q in zip(pts, pts[1:])
    )


def seconds(duration):
    return duration.sec + duration.nanosec * 1e-9


def max_jerk(traj):
    """Largest jerk of any joint [rad/s^3], by finite differences of the accelerations.

    This is the smoothness measure: a jump in acceleration between two points is a jolt.
    """
    pts = traj.joint_trajectory.points
    worst = 0.0
    for p, q in zip(pts, pts[1:]):
        dt = seconds(q.time_from_start) - seconds(p.time_from_start)
        if dt <= 1e-9 or not p.accelerations or not q.accelerations:
            continue
        worst = max(worst, max(abs(b - a) / dt for a, b in zip(p.accelerations, q.accelerations)))
    return worst


def distance_mm(a, b):
    pa, pb = a.pose.position, b.pose.position
    return 1000.0 * math.sqrt((pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2 + (pa.z - pb.z) ** 2)


class SmokeTest(Node):
    def __init__(self):
        super().__init__("planner_smoke_test")
        self.plan_cli = self.create_client(GetMotionPlan, "plan_kinematic_path")
        self.fk_cli = self.create_client(GetPositionFK, "compute_fk")
        for cli in (self.plan_cli, self.fk_cli):
            if not cli.wait_for_service(timeout_sec=10.0):
                raise RuntimeError(f"service {cli.srv_name} not available; is move_group running?")

    def call(self, cli, req):
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=30.0)
        return fut.result()

    def fk(self, values, names=JOINTS):
        req = GetPositionFK.Request()
        req.header.frame_id = "base_link"
        req.fk_link_names = [TIP]
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = list(values)
        return self.call(self.fk_cli, req).pose_stamped[0]

    def plan(self, pipeline, planner, goal):
        req = GetMotionPlan.Request()
        mpr: MotionPlanRequest = req.motion_plan_request
        mpr.group_name = GROUP
        mpr.pipeline_id = pipeline
        mpr.planner_id = planner
        mpr.num_planning_attempts = 1
        mpr.allowed_planning_time = PLANNING_TIME
        mpr.max_velocity_scaling_factor = 0.2
        mpr.max_acceleration_scaling_factor = 0.2
        mpr.start_state.joint_state.name = JOINTS
        mpr.start_state.joint_state.position = list(START)
        mpr.goal_constraints.append(goal)
        return self.call(self.plan_cli, req).motion_plan_response


def parse_args(argv):
    by_name = {planner.lower(): (pipeline, planner) for pipeline, planner in PLANNERS}
    parser = argparse.ArgumentParser(
        prog="planner_smoke_test", description="Plan (without executing) the test goals with the chosen planners."
    )
    parser.add_argument("planners", nargs="*", metavar="PLANNER", help="planner_id(s) to test; default: all")
    parser.add_argument("--goal", choices=list(GOALS), action="append", help="test only this goal (repeatable)")
    parser.add_argument("--list", action="store_true", help="list the available planners and exit")
    args = parser.parse_args(argv)
    if args.list:
        for pipeline, planner in PLANNERS:
            print(f"{planner:<22} pipeline {pipeline}")
        raise SystemExit(0)
    unknown = [name for name in args.planners if name.lower() not in by_name]
    if unknown:
        parser.error(f"unknown planner(s): {', '.join(unknown)}. Available: {', '.join(p for _, p in PLANNERS)}")
    planners = [by_name[name.lower()] for name in args.planners] or PLANNERS
    goals = {name: GOALS[name] for name in (args.goal or GOALS)}
    return planners, goals


def main():
    # Strip ROS arguments (--ros-args ...) before parsing our own.
    planners, goals = parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = SmokeTest()
    print(
        f"{'goal':<6} {'planner':<22} {'ok':<4} {'plan_s':>7} {'exec_s':>7} {'points':>6} "
        f"{'path_rad':>8} {'jerk_max':>9} {'tcp_err_mm':>10}"
    )
    failures = 0
    for goal_name, values in goals.items():
        target_pose = node.fk(values)
        for pipeline, planner in planners:
            goal = pose_goal(target_pose) if planner == "LIN" else joint_goal(values)
            res = node.plan(pipeline, planner, goal)
            ok = res.error_code.val == 1
            failures += not ok
            if not ok:
                print(f"{goal_name:<6} {planner:<22} NO   {res.planning_time:7.3f}  error_code={res.error_code.val}")
                continue
            pts = res.trajectory.joint_trajectory.points
            # Precision at the target: where the gripper ends up vs. where it should be.
            tcp_err = distance_mm(node.fk(pts[-1].positions, res.trajectory.joint_trajectory.joint_names), target_pose)
            print(
                f"{goal_name:<6} {planner:<22} yes  {res.planning_time:7.3f} {seconds(pts[-1].time_from_start):7.2f} "
                f"{len(pts):6d} {joint_path_length(res.trajectory):8.3f} {max_jerk(res.trajectory):9.2f} {tcp_err:10.3f}"
            )
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
