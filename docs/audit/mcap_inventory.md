# Sampled MCAP topic inventory

Rates and timestamp offsets are observed bag properties, not calibrated source-clock errors. Header counts count TF transform stamps individually. Counts/types checked against ROS bag metadata.

## three-camera-20261128T075121Z_0.mcap

SHA-256: `811d45732added2012751371e6c9968bc2551bf3bdab69da7dfd8d9615c3011e`; 51,632 messages over 18.104847 s.

| Topic | Type | N | Bag-average Hz | Active-span Hz | Median log gap (ms) | Median log−publish (ms) | Header nonzero/total | Median log−header (ms) |
|---|---|---|---|---|---|---|---|---|
| `/gripper/finger_position_controller/commands` | `std_msgs/msg/Float64MultiArray` | 312 | 17.23 | 20.14 | 50.000 | 0.066 | 0/0 | — |
| `/gripper/joint_states` | `sensor_msgs/msg/JointState` | 1801 | 99.48 | 99.99 | 9.997 | 0.139 | 1801/1801 | 0.164 |
| `/hand_guiding/active` | `std_msgs/msg/Bool` | 881 | 48.66 | 49.51 | 20.181 | 0.121 | 0/0 | — |
| `/io_and_status_controller/robot_mode` | `ur_dashboard_msgs/msg/RobotMode` | 1 | 0.06 | — | — | 3371056.448 | 0/0 | — |
| `/io_and_status_controller/robot_program_running` | `std_msgs/msg/Bool` | 1 | 0.06 | — | — | 3371048.751 | 0/0 | — |
| `/io_and_status_controller/safety_mode` | `ur_dashboard_msgs/msg/SafetyMode` | 1 | 0.06 | — | — | 3371059.018 | 0/0 | — |
| `/joint_states` | `sensor_msgs/msg/JointState` | 8892 | 491.14 | 494.11 | 1.994 | 0.166 | 8892/8892 | 0.189 |
| `/joint_trajectory_controller/controller_state` | `control_msgs/msg/JointTrajectoryControllerState` | 8866 | 489.70 | 495.86 | 1.997 | 0.058 | 8866/8866 | 0.078 |
| `/joint_trajectory_controller/joint_trajectory` | `trajectory_msgs/msg/JointTrajectory` | 309 | 17.07 | 20.00 | 50.001 | 0.109 | 0/309 | — |
| `/left_camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | 555 | 30.65 | 30.86 | 32.405 | 0.046 | 555/555 | 16.446 |
| `/left_camera/color/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 554 | 30.60 | 30.80 | 32.408 | 0.219 | 554/554 | 16.397 |
| `/right_camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | 530 | 29.27 | 30.86 | 32.402 | 0.047 | 530/530 | 17.580 |
| `/right_camera/color/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 530 | 29.27 | 30.86 | 32.400 | 0.227 | 530/530 | 17.541 |
| `/speed_scaling_state_broadcaster/speed_scaling` | `std_msgs/msg/Float64` | 8884 | 490.70 | 493.78 | 1.995 | 0.182 | 0/0 | — |
| `/tcp_pose_broadcaster/pose` | `geometry_msgs/msg/PoseStamped` | 8866 | 489.70 | 495.69 | 1.996 | 0.088 | 8866/8866 | 0.102 |
| `/tf` | `tf2_msgs/msg/TFMessage` | 9558 | 527.92 | 531.42 | 1.978 | 0.156 | 12918/12918 | 0.249 |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | 5 | 0.28 | 4.75 | 206.048 | 4641955.301 | 20/20 | 3372653.255 |
| `/wrist_camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | 543 | 29.99 | 29.96 | 33.371 | 0.049 | 543/543 | 29.381 |
| `/wrist_camera/color/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 543 | 29.99 | 29.96 | 33.376 | 0.221 | 543/543 | 29.333 |

Trajectory payload layout: (positions, velocities, accelerations, effort counts, point time_from_start ns).
- 309×: `['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']`, `[(6, 6, 0, 0, 50000000)]`
- First arm trajectory: log ns, publish ns, header ns, point positions = `(1795852285070796528, 1795852285070673311, 0, [[-2.9108176567126667, -1.3859949230292814, -2.076213444488527, -1.1763386660197754, 1.5717227240753173, 0.8752419300041181]])`
- First controller state position arrays: `{'reference': [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.6151733071795862], 'feedback': [-2.932035509740011, -1.2789696019938965, -2.0761866569519043, -1.365498886709549, 1.5704931020736694, 0.6151613593101501], 'error': [7.509740011180099e-06, 1.0601993896575124e-05, 2.7656951904209137e-05, -2.7113290451019623e-05, -1.9102073669508002e-05, 1.1947869436035319e-05], 'output': [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.6151733071795862]}`
- Gripper command: array lengths `[1]`, first-element range 0.139000–0.695000, most common [((0.13899999999999996,), 149), ((0.695,), 97), ((0.432249389469972,), 9)].

## three-camera-20261128T080711Z_0.mcap

SHA-256: `d6461cfc8dddc8d821875b2c154b7656a7e53b1eb41f2556d23e245a473f721f`; 8,463 messages over 3.602997 s.

| Topic | Type | N | Bag-average Hz | Active-span Hz | Median log gap (ms) | Median log−publish (ms) | Header nonzero/total | Median log−header (ms) |
|---|---|---|---|---|---|---|---|---|
| `/gripper/finger_position_controller/commands` | `std_msgs/msg/Float64MultiArray` | 0 | 0.00 | — | — | — | 0/0 | — |
| `/gripper/joint_states` | `sensor_msgs/msg/JointState` | 103 | 28.59 | 100.01 | 9.994 | 0.168 | 103/103 | 0.190 |
| `/hand_guiding/active` | `std_msgs/msg/Bool` | 168 | 46.63 | 49.51 | 20.186 | 0.127 | 0/0 | — |
| `/io_and_status_controller/robot_mode` | `ur_dashboard_msgs/msg/RobotMode` | 1 | 0.28 | — | — | 4320703.306 | 0/0 | — |
| `/io_and_status_controller/robot_program_running` | `std_msgs/msg/Bool` | 1 | 0.28 | — | — | 4320702.929 | 0/0 | — |
| `/io_and_status_controller/safety_mode` | `ur_dashboard_msgs/msg/SafetyMode` | 1 | 0.28 | — | — | 4320702.703 | 0/0 | — |
| `/joint_states` | `sensor_msgs/msg/JointState` | 1495 | 414.93 | 495.08 | 1.997 | 0.179 | 1495/1495 | 0.203 |
| `/joint_trajectory_controller/controller_state` | `control_msgs/msg/JointTrajectoryControllerState` | 1494 | 414.65 | 495.01 | 1.997 | 0.057 | 1494/1494 | 0.077 |
| `/joint_trajectory_controller/joint_trajectory` | `trajectory_msgs/msg/JointTrajectory` | 0 | 0.00 | — | — | — | 0/0 | — |
| `/left_camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | 105 | 29.14 | 30.86 | 32.410 | 0.046 | 105/105 | 16.168 |
| `/left_camera/color/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 105 | 29.14 | 30.86 | 32.414 | 0.231 | 105/105 | 16.111 |
| `/right_camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | 105 | 29.14 | 30.86 | 32.402 | 0.047 | 105/105 | 17.957 |
| `/right_camera/color/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 104 | 28.86 | 30.86 | 32.401 | 0.196 | 104/104 | 17.908 |
| `/speed_scaling_state_broadcaster/speed_scaling` | `std_msgs/msg/Float64` | 1488 | 412.99 | 492.70 | 1.997 | 0.192 | 0/0 | — |
| `/tcp_pose_broadcaster/pose` | `geometry_msgs/msg/PoseStamped` | 1497 | 415.49 | 496.03 | 1.997 | 0.083 | 1497/1497 | 0.097 |
| `/tf` | `tf2_msgs/msg/TFMessage` | 1584 | 439.63 | 442.19 | 1.981 | 0.173 | 2054/2054 | 0.260 |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | 5 | 1.39 | 1.67 | 130.741 | 5590429.214 | 20/20 | 4321707.318 |
| `/wrist_camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | 102 | 28.31 | 29.96 | 33.376 | 0.046 | 102/102 | 29.388 |
| `/wrist_camera/color/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 105 | 29.14 | 29.96 | 33.379 | 0.228 | 105/105 | 29.334 |
- First controller state position arrays: `{'reference': [-2.8019896189319056, -1.6062542400755824, -2.11545467376709, -0.9276443880847474, 1.545729160308838, 0.8421444892883301], 'feedback': [-2.8019982020007532, -1.6062523327269496, -2.1154468059539795, -0.927671806221344, 1.5457379817962646, 0.8421550393104553], 'error': [8.58306884765625e-06, -1.9073486328125e-06, -7.867813110351562e-06, 2.7418136596679688e-05, -8.821487426757812e-06, -1.055002212524414e-05], 'output': [-2.8019896189319056, -1.6062542400755824, -2.11545467376709, -0.9276443880847474, 1.545729160308838, 0.8421444892883301]}`
