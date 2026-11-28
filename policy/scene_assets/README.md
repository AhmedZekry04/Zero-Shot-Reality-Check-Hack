# Collision model asset provenance

- `ur12e/*.stl`: UR10e collision shells selected by the UR12e configuration in Universal Robots ROS 2 Description, revision `0eb1a861f7772fceb38510d90fa2f98ec668070c`, as distributed in the a4979fc pack. BSD-3-Clause notice: `ur12e/LICENSE`. The joint transforms in the policy are from the documented UR12e kinematics.
- `robotiq_2f140/`: Geodude Assets Robotiq 2F-140 model (revision `f130a8f435ef7780fbc28014805c25cce6acd67b`) as distributed in the a4979fc pack, including its drive tuning and the Robotiq ROS meshes (revision `31c57bbb052063d6b6c3e9602dbc534db1e9831b`). Original notices are retained in that directory.
- The table and pedestal dimensions are from the published `cell/cell.json`; primitive fixture/tray geometry and recess dimensions are based on `fixture/fixture_v3.json`, and fastener envelopes on the documented kit dimensions. No organizer scene MJCF, fixture or cell meshes are used.
