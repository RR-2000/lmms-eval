# MOVi-A scale-free flow-map tasks

This suite ports the causal attention-knockout idea to the local Qwen3-VL
implementation.  It uses twelve unmodified RGB frames and never supplies
screen/scene units, boxes, tracks, rulers, or physical-state text.

## Tasks

| task | choices | label definition |
|---|---:|---|
| identify target color/shape | 5 | appearance of the object whose center is leftmost at frame 0 |
| moved or stationary | 2 | image-center displacement; stationary if `< 0.012` normalized image units |
| faster of two | 2 | greater mean annotated 3D speed over the 12 displayed frames; near ties excluded |
| left or right | 2 | sign of dominant horizontal image-center displacement |
| collision or no collision | 2 | pair-specific object-object contact; floor contacts excluded |
| greatest path of five | 5 | greatest sampled 3D path length among scenes containing five objects |
| five-way direction | 5 | dominant image-plane axis: left/right/up/down, plus stationary threshold above |

Every record stores its exact derivation in `ground_truth_json`.  The dataset
builder is `tools/build_movi_a_flow_tasks.py`; its default output is
`/home/ramanathan/data/movi_a_flow/qa.parquet`.

## Flow interventions

`qwen3_vl_flow` returns the model's ordinary generated answer to lmms-eval and
writes an additional JSONL record for every configured layer window.  Each
record contains baseline and knockout option probabilities, correct-option
probability change, token counts, task/QID, pathway, and layer range.

Supported pathways are:

- `cross_frame`: remove attention between visual tokens from different frames;
- `video_to_question`: question-token queries cannot attend to visual tokens;
- `video_to_options`: option-token queries cannot attend to visual tokens;
- `question_to_answer`: the final prompt token cannot attend to question tokens;
- `options_to_answer`: the final prompt token cannot attend to option tokens.

The full PBS array is `pbs_movi_a_flow_maps.sh`.  It runs one pathway per array
element with overlapping nine-layer windows across all 36 language layers.

```bash
python tools/build_movi_a_flow_tasks.py --samples-per-task 500
qsub pbs_movi_a_flow_maps.sh
```

For a small manual run, override the sample count and windows:

```bash
qsub -v FLOW_SAMPLES_PER_TASK=1,FLOW_WINDOWS=0-0,FLOW_RUN_NAME=flow_smoke \
  pbs_movi_a_flow_maps.sh
```

The suite measures causal dependence within Qwen's language transformer.  The
current Qwen vision encoder processes each image independently, so cross-frame
integration is expected to appear after visual tokens enter the language
transformer; this suite does not claim to intervene inside the vision encoder.
