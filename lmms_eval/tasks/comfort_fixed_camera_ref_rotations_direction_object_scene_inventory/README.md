# Fixed-camera COMFORT reference rotations with scene inventory

This task is identical to
`comfort_fixed_camera_ref_rotations_direction_object`, except that every
direction-answer and object-answer prompt includes a line listing all five
objects visible in the scene. Object names and their order are read from the
matching record in the dataset's `scenes.jsonl` manifest.

Example:

> The following objects are in the scene: dog, sofa, horsel, car sedan, and bicycle mountain.

The dataset, paired metrics, rotation metadata, and generated submission
format are otherwise unchanged.
