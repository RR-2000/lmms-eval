# Fixed-camera COMFORT reference-front arrow verification

This binary diagnostic uses the 2,000 rendered scene/yaw permutations from
`COMFORT_Multi_3D_Fixed_Camera_Ref_Rotations`. It creates two examples for every
permutation (4,000 examples total) while leaving the RGB and scene geometry
unchanged:

- `correct_or_close`: a cyan arrow at -30, 0, or +30 screen-space degrees from
  the projected reference-front vector; the correct answer is **Yes**.
- `incorrect`: a cyan arrow at -90, +90, or 180 screen-space degrees from the
  projected reference-front vector; the correct answer is **No**.

The offsets cycle deterministically across scene IDs. Yes/No option order is
also deterministically counterbalanced. A red `REF` box identifies the reference
object, and the cyan arrow begins at its bounding-box center.

The front vector is derived from the authoritative 3D displacement from the
reference object to the object marked `reference_direction: front` in each
scene record. It is perspective-projected into the image before applying the
diagnostic angular offset.

The task reports overall, positive, negative, exact-front, near-front, balanced,
Yes-rate, and parsing metrics. Its submission JSON preserves the source scene,
reference yaw, arrow offset, raw answer, parsed answer, score, prompt, and image
path for conditioned analysis.

```bash
python -m lmms_eval \
  --model qwen3_vl_experiments \
  --model_args pretrained=Qwen/Qwen3-VL-8B-Instruct \
  --tasks comfort_fixed_camera_ref_front_arrow_verification \
  --batch_size 1 \
  --output_path outputs/comfort_fixed_camera_ref_front_arrow_verification_8
```
