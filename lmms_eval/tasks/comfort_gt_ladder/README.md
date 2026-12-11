# COMFORT GT assistance ladder (SymPL-style vs overlay)

Two tasks on the 4,000 `COMFORT_Oriented_3D` questions (500 scenes x
left/right/front/behind x object/direction answers):

- `comfort_gt_ladder_sympl`: a SymPL-style top-down symbolic canvas (512x512,
  black background, coloured dots, no photo).
- `comfort_gt_ladder_overlay`: the original photo with aids drawn on it
  (FrameBind-style projected axes).

Every aid is built from ground truth in `scenes.jsonl`. Each level adds one
piece of GT to both pipelines; the question, options and answer format
(one option letter) never change.

| Level | GT added | SymPL canvas | Overlay on photo | Model still has to |
|---|---|---|---|---|
| L0 | nothing | original photo (same as overlay L0) | original photo | everything |
| L1 | object positions | top-down map in camera view, dots + colour legend | coloured boxes + colour legend | find heading, change viewpoint, read relation |
| L2 | + reference heading | + cyan facing arrow (camera view) | + projected cyan facing arrow | derive other axes, rotate mentally |
| L3 | + four reference axes | map rotated so the reference faces up + labelled axes | four labelled 3D-projected arrows | decide which axis each object lies on |
| L4 | + relation regions | four labelled 90-degree wedges | same wedges projected on the ground | read which region holds which object |
| L5 | + question-specific highlight | object rows: queried wedge yellow; direction rows: target ringed yellow | queried ground wedge yellow / target boxed yellow | read the highlight, pick the option |
| L6 | + direction labels (ceiling) | each dot labelled with its direction | each box labelled with its direction | match text to an option |

Levels are cumulative. From L1 on, both pipelines receive the same colour
legend in text (`the red dot/box is the dog; ...`). Colours are assigned by a
scene-seeded shuffle and never encode a relation.

## Ground truth

`geometry.py` builds the reference axes from the reference's GT orientation
matrix (per-asset front column in `ASSET_FRONT_AXIS`) and its vertical axis.
It never uses the placed target objects. At load time `validate_scenes()`
checks that the derived axes reproduce `objects_at_reference_directions` for
every scene (currently 500/500) and the task refuses to run otherwise. The
focal length is fitted from GT box centres (about 571 px at 512 px width;
median horizontal residual about 3.5 px).

## Running

```bash
COMFORT_LADDER_LEVEL=L3 \
COMFORT_LADDER_IMAGE_DIR=outputs/ladder/sympl/L3/images \
LMMS_FIRST_TOKEN_PROBS_DIR=outputs/ladder/sympl/L3/first_token_probs \
python -m lmms_eval --model qwen3_vl_experiments \
  --model_args max_num_frames=32,pretrained=Qwen/Qwen3-VL-8B-Instruct \
  --tasks comfort_gt_ladder_sympl --batch_size 1 --log_samples \
  --output_path outputs/ladder/sympl/L3/evaluation
```

On the cluster, set `PIPELINE` and `LEVELS` at the top of
`pbs_run_comfort_gt_ladder.sh` and `qsub` it; it runs the listed levels in
sequence. L0 is the same photo for both pipelines, so run it once. Outputs go
to `outputs/comfort_gt_ladder_8/<pipeline>/<level>/`.

| Variable | Meaning |
|---|---|
| `COMFORT_LADDER_LEVEL` | required, `L0`..`L6` |
| `COMFORT_LADDER_PERMS` | cyclic option orders, default `0,1,2,3` (16,000 records) |
| `COMFORT_LADDER_IMAGE_DIR` | save each distinct model-visible image once |
| `LMMS_FIRST_TOKEN_PROBS_DIR` | `qwen3_vl_experiments` writes first-token A..H probabilities and top-10 tokens per request to `<dir>/<task>.jsonl` |

## Traces

- `evaluation/submissions/comfort_gt_ladder_<pipeline>_<level>_*.json`: every
  record with the full prompt, options in the evaluated order, gold and
  predicted letter and answer text, option permutation, colour legend,
  camera-viewpoint answer, `agrees_with_camera`, reference facing azimuth
  relative to the camera, and the model-visible image path.
- `evaluation/*/..._samples_*.jsonl`: lmms-eval per-sample log (raw response).
- `first_token_probs/<task>.jsonl`: option-letter probabilities, joined to
  records by `qid`.
- `images/`: one PNG per scene and level (per queried relation or target at L5+).

Pair object/direction rows by `source_relation_id` (`scene::relation::p<k>`);
group the four orders of one question by `base_qid`.
