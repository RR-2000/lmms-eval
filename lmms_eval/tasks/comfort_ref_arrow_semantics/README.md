# COMFORT reference-only arrow-semantics suite

This suite tests whether a VLM understands the physical front of a reference
object. It uses the 2,000 scene/yaw records from the fixed-camera COMFORT
rotation dataset, but reconstructs every input as a neutral 512x512 canvas that
contains only a tight crop of the reference object. All annotated non-reference
object regions are blanked before cropping. Arrows are then drawn from the
reference center.

No task asks about or uses another scene object. No task uses lettered answers.

| Task | Records | Response |
|---|---:|---|
| `comfort_ref_arrow_single_alignment` | 16,000 | `aligned` / `misaligned` over eight offsets |
| `comfort_ref_arrow_two_choice` | 4,000 | color of the closer of two arrows, with color swap |
| `comfort_ref_arrow_four_choice` | 8,000 | front-arrow color over four color permutations |
| `comfort_ref_arrow_correction` | 10,000 | `clockwise`, `counterclockwise`, or `unchanged` |
| `comfort_ref_arrow_front_back_axis` | 4,000 | front endpoint color, with color swap |
| `comfort_ref_arrow_clock_heading` | 2,000 | nearest of eight clock directions |
| `comfort_ref_arrow_object_specific_prompt` | 4,000 | four-arrow color under generic/specific prompts |
| `comfort_ref_arrow_prompt_ladder` | 10,000 | four-arrow color under five prompt levels |

The combined group is `comfort_ref_arrow_semantics_suite` (58,000 records).

Common metrics report per-record accuracy and parsing, the fraction of scene/yaw
groups for which every controlled condition is correct, and the fraction of
four-yaw rotation groups entirely correct. Prompt tasks additionally report
semantic response consistency across their prompt variants. Submission records
retain all arrow angles, color assignments, prompts, yaws, source IDs, raw
answers, and parsed answers.
