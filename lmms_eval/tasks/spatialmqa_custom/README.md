# SpatialMQA task scopes

The canonical task names match the populations used by
`Dir_Clr/followup/framebind_optimized`:

| Task | Test rows | Scope |
|---|---:|---|
| `spatialmqa_4_direction` | 510 | Four-option questions that adopt a named agent's viewpoint |
| `spatialmqa_2_direction` | 510 | The same source questions reduced to the answer and its opposite |

Explicit aliases `spatialmqa_4_direction_agent_viewpoint` and
`spatialmqa_2_direction_answer_pair` select the same respective populations.

The broader source populations remain available under unambiguous names:

| Task | Test rows | Scope |
|---|---:|---|
| `spatialmqa_4_direction_all` | 795 | Every four-option direction question in the test split |
| `spatialmqa_2_direction_native` | 138 | Native two-option direction questions from the release |

This distinction is important: the 510-row binary set is derived from the
matched four-option set and is not the release's native 138-row binary set.
