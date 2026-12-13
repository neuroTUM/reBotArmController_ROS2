"""Plan-only planner benchmark: the same goals with each planner through move_group.

Nothing is executed, so it is safe on the real arm. Run while demo.launch.py or
hardware.launch.py is up:

    ros2 run rebotarm_moveit_demos planner_benchmark                       # all planners, all goals, 1 run
    ros2 run rebotarm_moveit_demos planner_benchmark RRTConnect PTP STOMP  # only these planners
    ros2 run rebotarm_moveit_demos planner_benchmark --goal small --runs 10 --csv results.csv
    ros2 run rebotarm_moveit_demos planner_benchmark RRTstar --budgets 0.5 1 2 5 --runs 5  # quality vs. time
    ros2 run rebotarm_moveit_demos planner_benchmark --list                # planner names

Planner names are the planner_id values in PLANNERS; case does not matter. Each
plan starts from START, not from the arm's current pose, so results do not depend
on where the arm is.

Smoothness columns come from trajectory_metrics.py: path_* (joint-space geometry), tcp_* (gripper
path via FK), traj_* (jerk, LDLJ, SPARC and start/stop acceleration of the timed trajectory).
"""

import argparse
import csv
import math
import os
import statistics
import sys
import time

import rclpy
from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    OrientationConstraint,
    PositionConstraint,
)
from moveit_msgs.srv import GetMotionPlan, GetPositionFK
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from shape_msgs.msg import SolidPrimitive

from rebotarm_moveit_demos.trajectory_metrics import all_metrics, failure_type

try:  # optional: clearance service from neuromotion-robotics (ros_ws/src/neuromotion_planning_tools)
    from neuromotion_planning_tools.srv import ComputeClearance
except ImportError:
    ComputeClearance = None

GROUP = "arm"
TIP = "gripper_tcp"
JOINTS = [f"joint{i}" for i in range(1, 7)]

# Every plan starts here, not at home: at home joint2 and joint3 sit at their limit with the
# arm folded, where encoder noise makes the start invalid and Pilz LIN finds no IK.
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

# Planners that need a Cartesian pose goal instead of a joint goal.
POSE_GOAL_PLANNERS = {"LIN"}

DEFAULT_PLANNING_TIME = 5.0  # [s] budget per plan; RRTstar and PRMstar always use all of it
SCALING = 0.2  # velocity and acceleration scaling of the planned trajectories
GOAL_TOLERANCE = 1e-4  # [rad] per joint for joint goals

CSV_FIELDS = [
    "time",
    "goal",
    "pipeline",
    "planner",
    "run",
    "budget_s",
    "ok",
    "error_code",
    "failure_type",
    "planning_time_s",
    "duration_s",
    "points",
    "path_length_rad",
    "tcp_error_mm",
    "min_clearance_m",
    # smoothness, see trajectory_metrics.py
    "path_directness",
    "path_turning_rad",
    "path_max_curvature",
    "tcp_length_m",
    "tcp_directness",
    "tcp_turning_rad",
    "tcp_max_curvature",
    "traj_peak_jerk",
    "traj_rms_jerk",
    "traj_ldlj",
    "traj_sparc",
    "traj_boundary_accel",
]

TCP_SAMPLES = 60  # FK calls per trajectory for the TCP path metrics


# ----------------------------------------------------------------- goals
def joint_goal(values):
    return Constraints(
        joint_constraints=[
            JointConstraint(
                joint_name=name,
                position=v,
                tolerance_above=GOAL_TOLERANCE,
                tolerance_below=GOAL_TOLERANCE,
                weight=1.0,
            )
            for name, v in zip(JOINTS, values)
        ]
    )


def pose_goal(pose_stamped):
    """Pose goal as position + orientation constraints, the form Pilz LIN expects."""
    position = PositionConstraint(header=pose_stamped.header, link_name=TIP, weight=1.0)
    position.constraint_region.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[1e-4]))
    position.constraint_region.primitive_poses.append(pose_stamped.pose)
    orientation = OrientationConstraint(
        header=pose_stamped.header,
        link_name=TIP,
        orientation=pose_stamped.pose.orientation,
        absolute_x_axis_tolerance=1e-3,
        absolute_y_axis_tolerance=1e-3,
        absolute_z_axis_tolerance=1e-3,
        weight=1.0,
    )
    return Constraints(position_constraints=[position], orientation_constraints=[orientation])


# --------------------------------------------------------------- metrics
def seconds(duration):
    return duration.sec + duration.nanosec * 1e-9


def joint_path_length(points):
    """Sum of the joint-space distances between consecutive points [rad]."""
    return sum(
        math.sqrt(sum((b - a) ** 2 for a, b in zip(p.positions, q.positions))) for p, q in zip(points, points[1:])
    )


def smoothness(node, traj):
    """Path and trajectory smoothness (trajectory_metrics.all_metrics), with the TCP path from FK."""
    pts = traj.points
    step = max(1, len(pts) // TCP_SAMPLES)
    picked = pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else [])
    tcp = []
    for p in picked:
        pos = node.fk(p.positions, traj.joint_names).pose.position
        tcp.append((pos.x, pos.y, pos.z))
    m = all_metrics(traj, tcp)
    return {
        "path_directness": round(m["path_directness"], 4),
        "path_turning_rad": round(m["path_turning"], 4),
        "path_max_curvature": round(m["path_max_curvature"], 3),
        "tcp_length_m": round(m["tcp_length"], 4),
        "tcp_directness": round(m["tcp_directness"], 4),
        "tcp_turning_rad": round(m["tcp_turning"], 4),
        "tcp_max_curvature": round(m["tcp_max_curvature"], 3),
        "traj_peak_jerk": round(m["traj_peak_jerk"], 4),
        "traj_rms_jerk": round(m["traj_rms_jerk"], 4),
        "traj_ldlj": round(m["traj_ldlj"], 3),
        "traj_sparc": round(m["traj_sparc"], 3),
        "traj_boundary_accel": round(m["traj_boundary_accel"], 4),
    }


def distance_mm(a, b):
    pa, pb = a.pose.position, b.pose.position
    return 1000.0 * math.dist((pa.x, pa.y, pa.z), (pb.x, pb.y, pb.z))


# ------------------------------------------------------------ MoveIt calls
class MoveItClient(Node):
    def __init__(self):
        super().__init__("planner_benchmark")
        self.plan_cli = self.create_client(GetMotionPlan, "plan_kinematic_path")
        self.fk_cli = self.create_client(GetPositionFK, "compute_fk")
        for cli in (self.plan_cli, self.fk_cli):
            if not cli.wait_for_service(timeout_sec=10.0):
                raise RuntimeError(f"service {cli.srv_name} not available; is move_group running?")
        self.clearance_cli = None
        if ComputeClearance is not None:
            cli = self.create_client(ComputeClearance, "compute_clearance")
            if cli.wait_for_service(timeout_sec=2.0):
                self.clearance_cli = cli
        if self.clearance_cli is None:
            self.get_logger().info("no /compute_clearance service: min_clearance_m stays empty")

    def clearance(self, trajectory):
        """Smallest distance to the scene's world objects along the trajectory [m], or None."""
        if self.clearance_cli is None:
            return None
        req = ComputeClearance.Request(trajectory=trajectory, stride=5)
        res = self.call(self.clearance_cli, req)
        return res.min_clearance if res.success and math.isfinite(res.min_clearance) else None

    def call(self, cli, req):
        future = cli.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=60.0)
        if future.result() is None:
            raise RuntimeError(f"no answer from {cli.srv_name}")
        return future.result()

    def fk(self, values, names=JOINTS):
        req = GetPositionFK.Request()
        req.header.frame_id = "base_link"
        req.fk_link_names = [TIP]
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = list(values)
        return self.call(self.fk_cli, req).pose_stamped[0]

    def plan(self, pipeline, planner, goal, planning_time):
        req = GetMotionPlan.Request()
        mpr = req.motion_plan_request
        mpr.group_name = GROUP
        mpr.pipeline_id = pipeline
        mpr.planner_id = planner
        mpr.num_planning_attempts = 1
        mpr.allowed_planning_time = planning_time
        mpr.max_velocity_scaling_factor = SCALING
        mpr.max_acceleration_scaling_factor = SCALING
        mpr.start_state.joint_state.name = JOINTS
        mpr.start_state.joint_state.position = list(START)
        mpr.goal_constraints.append(goal)
        return self.call(self.plan_cli, req).motion_plan_response


# -------------------------------------------------------------------- main
def parse_args(argv):
    by_name = {planner.lower(): (pipeline, planner) for pipeline, planner in PLANNERS}
    parser = argparse.ArgumentParser(
        prog="planner_benchmark", description="Plan (without executing) the test goals with the chosen planners."
    )
    parser.add_argument("planners", nargs="*", metavar="PLANNER", help="planner_id(s) to test; default: all")
    parser.add_argument("--goal", choices=list(GOALS), action="append", help="test only this goal (repeatable)")
    parser.add_argument("--runs", type=int, default=1, help="plans per planner and goal (default 1)")
    parser.add_argument(
        "--planning-time", type=float, default=DEFAULT_PLANNING_TIME, help="time budget per plan [s] (default 5)"
    )
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        metavar="S",
        help="run every planner at each of these time budgets [s], e.g. --budgets 0.5 1 2 5 "
        "(path quality over planning time for RRTstar, PRMstar, ...); overrides --planning-time",
    )
    parser.add_argument("--csv", metavar="FILE", help="append one row per plan to this CSV file")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="skip the unrecorded first plan per planner (some planners, e.g. CHOMP, are slow on their first call)",
    )
    parser.add_argument("--list", action="store_true", help="list the available planners and exit")
    args = parser.parse_args(argv)
    if args.list:
        for pipeline, planner in PLANNERS:
            print(f"{planner:<22} pipeline {pipeline}")
        raise SystemExit(0)
    unknown = [name for name in args.planners if name.lower() not in by_name]
    if unknown:
        parser.error(f"unknown planner(s): {', '.join(unknown)}. Available: {', '.join(p for _, p in PLANNERS)}")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    args.planners = [by_name[name.lower()] for name in args.planners] or PLANNERS
    args.goals = {name: GOALS[name] for name in (args.goal or GOALS)}
    args.budgets = args.budgets or [args.planning_time]
    return args


def open_csv(path):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    handle = open(path, "a", newline="")
    writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
    if new:
        writer.writeheader()
    return handle, writer


def main():
    args = parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = MoveItClient()
    csv_file, writer = open_csv(args.csv) if args.csv else (None, None)

    targets = {name: node.fk(values) for name, values in args.goals.items()}

    def goal_for(planner, goal_name):
        return pose_goal(targets[goal_name]) if planner in POSE_GOAL_PLANNERS else joint_goal(args.goals[goal_name])

    if not args.no_warmup:
        first_goal = next(iter(args.goals))
        for pipeline, planner in args.planners:
            node.plan(pipeline, planner, goal_for(planner, first_goal), args.budgets[0])

    print(
        f"{'goal':<6} {'planner':<22} {'budget':>6} {'run':>3} {'ok':<4} {'plan_s':>7} {'exec_s':>7} "
        f"{'path_rad':>8} {'turn_rad':>8} {'tcp_m':>6} {'ldlj':>7} {'sparc':>6} {'jerk_pk':>7} "
        f"{'clear_mm':>8} {'tcp_err_mm':>10}"
    )
    results = {}  # (goal, planner, budget) -> list of row dicts
    for goal_name in args.goals:
        for pipeline, planner in args.planners:
            for budget in args.budgets:
                for run in range(1, args.runs + 1):
                    res = node.plan(pipeline, planner, goal_for(planner, goal_name), budget)
                    code = res.error_code.val
                    row = {
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "goal": goal_name,
                        "pipeline": pipeline,
                        "planner": planner,
                        "run": run,
                        "budget_s": budget,
                        "ok": code == MoveItErrorCodes.SUCCESS,
                        "error_code": code,
                        "failure_type": failure_type(code),
                        "planning_time_s": round(res.planning_time, 4),
                    }
                    if row["ok"]:
                        traj = res.trajectory.joint_trajectory
                        pts = traj.points
                        clearance = node.clearance(res.trajectory)
                        # Precision at the target: where the gripper ends up vs. where it should be.
                        row.update(
                            duration_s=round(seconds(pts[-1].time_from_start), 3),
                            points=len(pts),
                            path_length_rad=round(joint_path_length(pts), 4),
                            tcp_error_mm=round(
                                distance_mm(node.fk(pts[-1].positions, traj.joint_names), targets[goal_name]), 3
                            ),
                            min_clearance_m="" if clearance is None else round(clearance, 4),
                            **smoothness(node, traj),
                        )
                        clear = "-" if clearance is None else f"{clearance * 1000:.0f}"
                        print(
                            f"{goal_name:<6} {planner:<22} {budget:6.1f} {run:>3} yes  {row['planning_time_s']:7.3f} "
                            f"{row['duration_s']:7.2f} {row['path_length_rad']:8.3f} {row['path_turning_rad']:8.3f} "
                            f"{row['tcp_length_m']:6.3f} {row['traj_ldlj']:7.2f} {row['traj_sparc']:6.2f} "
                            f"{row['traj_peak_jerk']:7.3f} {clear:>8} {row['tcp_error_mm']:10.3f}"
                        )
                    else:
                        print(
                            f"{goal_name:<6} {planner:<22} {budget:6.1f} {run:>3} NO   {row['planning_time_s']:7.3f}  "
                            f"{row['failure_type']}"
                        )
                    results.setdefault((goal_name, planner, budget), []).append(row)
                    if writer:
                        writer.writerow(row)
                        csv_file.flush()

    if args.runs > 1 or len(args.budgets) > 1:
        print(
            f"\n{'goal':<6} {'planner':<22} {'budget':>6} {'success':>8} {'plan_s median':>14} "
            f"{'path_rad median':>16} {'ldlj median':>12}"
        )
        for (goal_name, planner, budget), rows in results.items():
            ok_rows = [r for r in rows if r["ok"]]

            def median(key, rows=ok_rows):
                return statistics.median(r[key] for r in rows) if rows else float("nan")

            print(
                f"{goal_name:<6} {planner:<22} {budget:6.1f} {len(ok_rows):>3}/{len(rows):<4} "
                f"{median('planning_time_s'):14.3f} {median('path_length_rad'):16.3f} {median('traj_ldlj'):12.2f}"
            )

    if csv_file:
        csv_file.close()
        print(f"\nresults appended to {args.csv}")
    failures = sum(not r["ok"] for rows in results.values() for r in rows)
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
