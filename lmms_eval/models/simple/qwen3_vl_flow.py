"""Qwen3-VL variant for Map-the-Flow-style causal attention knockout."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import threading

import torch

from lmms_eval.api.registry import register_model
from lmms_eval.models.simple.qwen3_vl_experiments import Qwen3_VL_Experiments, _find_subsequence


_WRITE_LOCK = threading.Lock()


@register_model("qwen3_vl_flow")
class Qwen3_VL_Flow(Qwen3_VL_Experiments):
    """Run ordinary generation plus causal prefill interventions.

    Configuration is deliberately environment based so PBS array elements can
    select intervention families without putting comma-rich values in
    ``--model_args``.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("attn_implementation", "sdpa")
        super().__init__(*args, **kwargs)
        self.flow_target = os.getenv("QWEN3_VL_FLOW_TARGET", "cross_frame").strip()
        self.flow_windows = self._parse_windows(os.getenv(
            "QWEN3_VL_FLOW_WINDOWS", "0-8,5-13,10-18,15-23,20-28,27-35"
        ))
        self.flow_output = Path(os.getenv("QWEN3_VL_FLOW_OUTPUT", "./flow_maps.jsonl"))

    @staticmethod
    def _parse_windows(value: str) -> list[tuple[int, int]]:
        windows = []
        for item in value.split(","):
            start, end = item.strip().split("-", 1)
            windows.append((int(start), int(end)))
        return windows

    def _attention_layers(self):
        return [
            module for module in self.model.modules()
            if module.__class__.__name__ == "Qwen3VLTextAttention" and hasattr(module, "layer_idx")
        ]

    @contextmanager
    def _knockout(self, start: int, end: int, spec: dict):
        selected = [layer for layer in self._attention_layers() if start <= int(layer.layer_idx) <= end]
        for layer in selected:
            layer._flow_knockout = spec
        try:
            yield
        finally:
            for layer in selected:
                if hasattr(layer, "_flow_knockout"):
                    del layer._flow_knockout

    def _subsequence_mask(self, input_ids: torch.Tensor, texts: list[str]) -> torch.Tensor:
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for batch_index, text in enumerate(texts):
            if not str(text).strip():
                continue
            sequence = list(map(int, input_ids[batch_index].detach().cpu().tolist()))
            variants = [text, text.strip(), " " + text.strip(), "\n" + text.strip()]
            for variant in variants:
                needle = self.tokenizer.encode(variant, add_special_tokens=False)
                start = _find_subsequence(sequence, needle) if needle else None
                if start is not None:
                    mask[batch_index, start:start + len(needle)] = True
                    break
        return mask

    def _section_mask(self, input_ids: torch.Tensor, start_marker: str, end_marker: str) -> torch.Tensor:
        """Locate a prompt section by stable headings, independent of BPE word boundaries."""
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for batch_index in range(input_ids.shape[0]):
            sequence = list(map(int, input_ids[batch_index].detach().cpu().tolist()))
            start = end = None
            start_len = 0
            for text in (start_marker, "\n" + start_marker, " " + start_marker):
                needle = self.tokenizer.encode(text, add_special_tokens=False)
                position = _find_subsequence(sequence, needle) if needle else None
                if position is not None:
                    start, start_len = position, len(needle)
                    break
            for text in (end_marker, "\n" + end_marker, " " + end_marker):
                needle = self.tokenizer.encode(text, add_special_tokens=False)
                position = _find_subsequence(sequence, needle) if needle else None
                if position is not None and (start is None or position > start):
                    end = position
                    break
            if start is not None and end is not None and end > start + start_len:
                mask[batch_index, start + start_len:end] = True
        return mask

    def _frame_ids(self, inputs, vision_indices: list[torch.Tensor]) -> torch.Tensor:
        result = torch.full_like(inputs.input_ids, -1, dtype=torch.long)
        grid = inputs.get("image_grid_thw")
        merge = int(getattr(self.model.config.vision_config, "spatial_merge_size", 1))
        for batch_index, indices in enumerate(vision_indices):
            if indices.numel() == 0:
                continue
            if grid is not None and int(inputs.input_ids.shape[0]) == 1:
                counts = [int(row[0]) * (int(row[1]) // merge) * (int(row[2]) // merge) for row in grid]
            else:
                frames = 12
                per_frame = int(indices.numel()) // frames
                counts = [per_frame] * frames
                counts[-1] += int(indices.numel()) - sum(counts)
            offset = 0
            for frame_index, count in enumerate(counts):
                chosen = indices[offset:offset + count]
                result[batch_index, chosen] = frame_index
                offset += count
                if offset >= int(indices.numel()):
                    break
        return result

    def _candidate_scores(self, logits: torch.Tensor, valid_letters: list[list[str]]) -> list[dict]:
        output = []
        log_z = torch.logsumexp(logits.float(), dim=-1)
        for batch_index, letters in enumerate(valid_letters):
            scores = {}
            for letter in letters:
                ids = set()
                for text in (letter, " " + letter):
                    encoded = self.tokenizer.encode(text, add_special_tokens=False)
                    if encoded:
                        ids.add(int(encoded[0]))
                value = torch.logsumexp(logits[batch_index, list(ids)].float(), dim=0) - log_z[batch_index]
                scores[letter] = {"log_probability": float(value.item()), "probability": float(value.exp().item())}
            output.append(scores)
        return output

    def _write_records(self, records: list[dict]) -> None:
        self.flow_output.parent.mkdir(parents=True, exist_ok=True)
        with _WRITE_LOCK, self.flow_output.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    @torch.inference_mode()
    def _analyze_prefill(self, inputs, chunk, contexts):
        if int(inputs.input_ids.shape[0]) != len(chunk):
            raise RuntimeError("qwen3_vl_flow requires one processed input per request")
        docs = []
        for _, _, _, doc_id, task, split in chunk:
            docs.append(self.task_dict[task][split][doc_id])

        vision_indices, vision_debug = self._locate_vision_token_indices(inputs.input_ids)
        vision_mask = torch.zeros_like(inputs.input_ids, dtype=torch.bool)
        for batch_index, indices in enumerate(vision_indices):
            vision_mask[batch_index, indices] = True
        question_mask = self._section_mask(inputs.input_ids, "Question:", "Options:")
        option_mask = torch.zeros_like(inputs.input_ids, dtype=torch.bool)
        valid_letters = []
        for batch_index, doc in enumerate(docs):
            letters = [letter for letter in "ABCDE" if str(doc.get(letter, "")).strip()]
            valid_letters.append(letters)
            for letter in letters:
                text = f"{letter}. {doc[letter]}"
                option_mask |= self._subsequence_mask(inputs.input_ids, [text if i == batch_index else "" for i in range(len(docs))])
        # Some BPE contexts merge the heading/newline with the first question
        # token, defeating exact subsequence matching.  Bound a fallback span
        # by the first option and the known tokenized question length.
        for batch_index, doc in enumerate(docs):
            if bool(question_mask[batch_index].any()):
                continue
            option_positions = torch.nonzero(option_mask[batch_index], as_tuple=False).squeeze(-1)
            if option_positions.numel() == 0:
                continue
            option_start = int(option_positions.min().item())
            question_length = len(self.tokenizer.encode(str(doc["question"]), add_special_tokens=False))
            start = max(0, option_start - question_length - 4)
            question_mask[batch_index, start:option_start] = True
        last_mask = torch.zeros_like(inputs.input_ids, dtype=torch.bool)
        attention = inputs.get("attention_mask")
        for batch_index in range(inputs.input_ids.shape[0]):
            last = int(torch.nonzero(attention[batch_index], as_tuple=False)[-1].item()) if attention is not None else inputs.input_ids.shape[1] - 1
            last_mask[batch_index, last] = True

        frame_ids = self._frame_ids(inputs, vision_indices)
        specs = {
            "cross_frame": {"kind": "cross_frame", "frame_ids": frame_ids},
            "video_to_question": {"kind": "edge", "query_mask": question_mask, "key_mask": vision_mask},
            "video_to_options": {"kind": "edge", "query_mask": option_mask, "key_mask": vision_mask},
            "question_to_answer": {"kind": "edge", "query_mask": last_mask, "key_mask": question_mask},
            "options_to_answer": {"kind": "edge", "query_mask": last_mask, "key_mask": option_mask},
        }
        if self.flow_target not in specs:
            raise ValueError(f"Unknown QWEN3_VL_FLOW_TARGET={self.flow_target}; choices={sorted(specs)}")
        spec = specs[self.flow_target]
        spec["sequence_length"] = int(inputs.input_ids.shape[1])

        baseline = self.model(**inputs, use_cache=False, output_attentions=False, return_dict=True).logits[:, -1, :]
        baseline_scores = self._candidate_scores(baseline, valid_letters)
        records = []
        for start, end in self.flow_windows:
            with self._knockout(start, end, spec):
                knocked = self.model(**inputs, use_cache=False, output_attentions=False, return_dict=True).logits[:, -1, :]
            knocked_scores = self._candidate_scores(knocked, valid_letters)
            for batch_index, doc in enumerate(docs):
                gold = str(doc["answer"])
                base_gold = baseline_scores[batch_index][gold]["probability"]
                knocked_gold = knocked_scores[batch_index][gold]["probability"]
                records.append({
                    "flow_version": 1,
                    "qid": str(doc["qid"]), "sequence_id": str(doc["sequence_id"]),
                    "subtask": str(doc["subtask"]), "prompt_sha1": hashlib.sha1(str(contexts[batch_index]).encode()).hexdigest(),
                    "target": self.flow_target, "layer_start": start, "layer_end": end,
                    "gold": gold, "valid_letters": valid_letters[batch_index],
                    "baseline_scores": baseline_scores[batch_index], "knockout_scores": knocked_scores[batch_index],
                    "gold_probability_delta": knocked_gold - base_gold,
                    "vision_locator": vision_debug,
                    "token_counts": {"vision": int(vision_mask[batch_index].sum()), "question": int(question_mask[batch_index].sum()),
                                     "options": int(option_mask[batch_index].sum())},
                })
        self._write_records(records)
        del baseline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
