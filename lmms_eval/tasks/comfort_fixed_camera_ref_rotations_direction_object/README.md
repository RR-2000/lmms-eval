# Fixed-camera 4COMFORT reference rotations

This task evaluates the controlled dataset at
`/home/ramanathan/data/COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations`.

Each sampled base scene is rendered at reference yaw 0, 90, 180, and 270
degrees. The camera and all four target objects remain fixed; only the
reference rotates. Object-centric relation labels are recomputed for each yaw.

The task preserves the source dataset's paired direction-answer and
object-answer questions, option orders, and standard COMFORT paired metrics.
Submission records additionally contain `base_scene_id` and
`reference_yaw_degrees` for intervention analysis.
