"""Fit-native person motion memory contracts for Head-Motion Plan S.

This module does not rebuild Round294A or Round295B.  The verified development
artifacts are loaded as immutable source references.  A future per-person
builder must call the legacy builders through :func:`legacy_builder_api`
instead of copying their geometry or segmentation logic.
"""

from __future__ import annotations

from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('TG/experiments/head_motion_plan_s/plan_s/memory_builder.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import csv
import importlib
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


TG_ROOT = Path(_SRC).resolve().parents[3]
LEGACY_DIR = TG_ROOT / "experiments" / "tg_native_cue_completion"
DEFAULT_ROUND294A = (
    TG_ROOT / "outputs/tg_native_stage1/macron/round294a_real_motion_options_20260711"
)
DEFAULT_ROUND294B = (
    TG_ROOT / "outputs/tg_native_stage1/macron/round294b_motion_only_prior_20260711"
)
DEFAULT_ROUND295B = (
    TG_ROOT
    / "outputs/tg_native_stage1/macron/round295b_two_stage_long_block_selector_20260711"
)
DEFAULT_SOURCE_SCENE = TG_ROOT / "data/macron"


@dataclass(frozen=True)
class NativePayload:
    """A contiguous native camera and torso/neck payload.

    Translation is never represented separately: ``source_start`` and
    ``source_stop`` index the same native TG camera and torso sequence.
    """

    source_start: int
    source_stop: int
    camera_source: Path
    torso_source: Path

    @property
    def duration(self) -> int:
        return self.source_stop - self.source_start


@dataclass(frozen=True)
class MemoryBlock:
    block_id: int
    start_option: int
    stop_option_exclusive: int
    family_counts: Mapping[str, int]
    descriptor: np.ndarray
    token_sequence: np.ndarray
    payload: NativePayload


@dataclass(frozen=True)
class MotionMemory:
    person_id: str
    split_source: str
    fit_end_exclusive: int
    blocks: tuple[MemoryBlock, ...]
    family_coverage: Mapping[str, int]
    source_hashes: Mapping[str, str]
    status: str

    def vocabulary_record(self) -> dict[str, Any]:
        total = max(sum(self.family_coverage.values()), 1)
        return {
            "person_id": self.person_id,
            "status": self.status,
            "block_count": len(self.blocks),
            "fit_end_exclusive": self.fit_end_exclusive,
            "family_coverage": {
                family: {
                    "option_occurrences": int(count),
                    "fraction": float(count / total),
                }
                for family, count in sorted(self.family_coverage.items())
            },
            "translation_policy": "native_camera_and_torso_payload_only",
            "split_source": self.split_source,
            "source_hashes": dict(self.source_hashes),
        }


@dataclass(frozen=True)
class PersonMemoryBuildRequest:
    """Future per-person wrapper request; all inputs must be pre-split and audited."""

    person_id: str
    source_scene: Path
    semantic_segments: Path
    output_dir: Path
    strict_train_frames: int
    fit_target_ratio: float = 0.64
    calib_target_ratio: float = 0.80
    round294a_dir: Path | None = None
    round294b_dir: Path | None = None
    fit_start: int = 0
    fit_end_exclusive: int | None = None
    excluded_sentence_groups: tuple[int, ...] = ()
    enforce_block_within_sentence_group: bool = False
    transition_reset_frames: tuple[int, ...] = ()
    forbidden_neck_frames: tuple[int, ...] = ()
    degenerate_seam_channels: tuple[str, ...] = ()


def filter_recurrent_edges_at_hard_resets(
    blocks: Sequence[Any],
    edges: Mapping[int, Sequence[int]],
    recurrent_ids: Iterable[int],
    reset_frames: Sequence[int],
) -> tuple[dict[int, list[int]], set[int]]:
    """Remove recurrent-graph edges whose endpoints belong to different R27 clips."""
    resets = sorted(set(map(int, reset_frames)))

    def clip_ordinal(block: Any) -> int:
        return sum(int(block.start_frame) >= boundary for boundary in resets)

    filtered = {
        int(source): [
            int(destination)
            for destination in destinations
            if clip_ordinal(blocks[int(source)]) == clip_ordinal(blocks[int(destination)])
        ]
        for source, destinations in edges.items()
    }
    recurrent = {
        int(block_id)
        for block_id in recurrent_ids
        if int(block_id) in filtered and len(filtered[int(block_id)]) > 0
    }
    return filtered, recurrent


def _fit_policy_seam_thresholds(
    selector: Any,
    *,
    percentile: float,
    reset_frames: Sequence[int],
    forbidden_neck_frames: Sequence[int],
    degenerate_channels: Sequence[str],
    excluded_memory_frames: Sequence[int] = (),
) -> tuple[Any, dict[str, Any]]:
    """Fit legacy p99.5 components after applying only amendment-defined exclusions."""

    api = _legacy_modules()
    r295 = api["round295"]
    r294d3 = api["round294d3"]
    reset = {int(value) for value in reset_frames}
    forbidden = {int(value) for value in forbidden_neck_frames}
    excluded = {int(value) for value in excluded_memory_frames}
    degenerate = {str(value) for value in degenerate_channels}
    allowed_channels = {
        "rotation_deg",
        "translation",
        "neck_zrms",
        "appearance_rms",
        "acceleration_zrms",
    }
    if not degenerate <= allowed_channels:
        raise ValueError(f"Unknown degenerate seam channels: {sorted(degenerate - allowed_channels)}")

    valid_steps = [
        r294d3.motion_step(selector.source_mats, frame - 1, frame)
        for frame in range(1, selector.fit_stop)
        if frame not in reset and not ({frame - 1, frame} & excluded)
    ]
    if not valid_steps:
        raise RuntimeError("No fit-local motion steps remain for seam fitting")
    selector.twist_scale = np.maximum(
        np.percentile(np.abs(np.stack(valid_steps)), 90, axis=0), 1.0e-5
    )

    if "neck_zrms" not in degenerate:
        endpoint_frames = sorted(
            {
                frame
                for option_id in selector.fit_option_ids
                for frame in selector.option_boundary_frames(int(option_id))
                if int(frame) not in forbidden and int(frame) not in excluded
            }
        )
        neck_values = [selector.neck_descriptor(frame) for frame in endpoint_frames]
        neck_values = [value for value in neck_values if np.isfinite(value).all()]
        if not neck_values:
            raise RuntimeError("No finite fit neck descriptors remain after amendment exclusions")
        selector.neck_scale = np.maximum(np.std(np.stack(neck_values), axis=0), 1.0e-3)

    arrays: dict[str, list[float]] = {
        "rotation_deg": [],
        "translation": [],
        "neck_zrms": [],
        "appearance_rms": [],
        "acceleration_zrms": [],
    }
    step_by_current: dict[int, np.ndarray] = {}
    for frame in range(1, selector.fit_stop):
        if frame in reset:
            continue
        pair = {frame - 1, frame}
        if pair & excluded:
            continue
        if pair & forbidden:
            continue
        arrays["rotation_deg"].append(
            math.degrees(
                r295.angle_between(
                    selector.source_mats[frame - 1, :3, :3],
                    selector.source_mats[frame, :3, :3],
                )
            )
        )
        arrays["translation"].append(
            float(
                np.linalg.norm(
                    selector.source_mats[frame, :3, 3]
                    - selector.source_mats[frame - 1, :3, 3]
                )
            )
        )
        if "neck_zrms" not in degenerate:
            value = selector.neck_difference(frame - 1, frame)
            if not np.isfinite(value):
                raise RuntimeError(f"Nonfinite neck difference remains at transition {frame - 1}->{frame}")
            arrays["neck_zrms"].append(float(value))
        arrays["appearance_rms"].append(selector.appearance_difference(frame - 1, frame))
        step_by_current[frame] = r294d3.motion_step(
            selector.source_mats, frame - 1, frame
        )
    for current in range(2, selector.fit_stop):
        if current in reset or current - 1 in reset:
            continue
        triple = {current - 2, current - 1, current}
        if (
            triple & forbidden
            or triple & excluded
            or current not in step_by_current
            or current - 1 not in step_by_current
        ):
            continue
        normalized = (step_by_current[current] - step_by_current[current - 1]) / selector.twist_scale
        arrays["acceleration_zrms"].append(
            float(np.sqrt(np.mean(normalized * normalized)))
        )

    values: dict[str, float] = {}
    for key, rows in arrays.items():
        if key in degenerate:
            values[key] = float("nan")
            continue
        array = np.asarray(rows, dtype=np.float64)
        if not array.size or not np.isfinite(array).all():
            raise RuntimeError(f"No finite values available for seam channel {key}")
        values[key] = float(np.percentile(array, float(percentile)))
    thresholds = r295.SeamThresholds(percentile=float(percentile), **values)
    record = {
        "percentile": float(percentile),
        **{
            key: (None if key in degenerate else float(value))
            for key, value in values.items()
        },
        "degenerate_seam_channels": sorted(degenerate),
        "active_seam_channels": sorted(allowed_channels - degenerate),
        "transition_reset_frames": sorted(reset),
        "forbidden_neck_frames": sorted(forbidden),
        "excluded_memory_frame_count": len(excluded),
        "excluded_memory_frame_intervals_inclusive": _integer_intervals(excluded),
        "forbidden_transition_policy": (
            "any seam window touching a forbidden or excluded-memory frame is ILLEGAL"
            if forbidden or excluded
            else "none"
        ),
        "replacement_value_filled": False,
        "finiteness_guard_passed_for_active_channels": all(
            np.isfinite(values[key]) for key in allowed_channels - degenerate
        ),
    }
    return thresholds, record


def _policy_selector_class(base: type) -> type:
    class PolicySelector(base):
        amendment_forbidden_frames: set[int]
        amendment_degenerate_channels: set[str]

        def seam_components(self, previous_previous_frame: int, previous_frame: int, option_id: int) -> dict[str, float]:
            components = dict(
                super().seam_components(previous_previous_frame, previous_frame, option_id)
            )
            frames = self.option_source_frames(int(option_id))
            window = {
                int(previous_previous_frame),
                int(previous_frame),
                int(frames[0]),
                int(frames[min(1, len(frames) - 1)]),
            }
            components["transition_illegal"] = bool(
                window & self.amendment_forbidden_frames
            )
            return components

        def compatible(self, components: Mapping[str, float], thresholds: Any) -> bool:
            if bool(components.get("transition_illegal", False)):
                return False
            limits = thresholds.as_dict()
            channels = (
                "rotation_deg",
                "translation",
                "neck_zrms",
                "appearance_rms",
                "acceleration_zrms",
            )
            return all(
                float(components[key]) <= float(limits[key])
                for key in channels
                if key not in self.amendment_degenerate_channels
            )

        def normalized_seam_cost(self, components: Mapping[str, float], thresholds: Any) -> float:
            if bool(components.get("transition_illegal", False)):
                return float("inf")
            limits = thresholds.as_dict()
            channels = [
                key
                for key in (
                    "rotation_deg",
                    "translation",
                    "neck_zrms",
                    "appearance_rms",
                    "acceleration_zrms",
                )
                if key not in self.amendment_degenerate_channels
            ]
            return float(
                np.mean(
                    [
                        (float(components[key]) / max(float(limits[key]), 1.0e-8)) ** 2
                        for key in channels
                    ]
                )
            )

    return PolicySelector


def build_person_memory(request: PersonMemoryBuildRequest) -> MotionMemory:
    """Build a fit-native memory by parameter-injecting the 294A/295B bodies."""
    if not request.person_id or int(request.strict_train_frames) <= 0:
        raise ValueError("Person ID and strict_train_frames are required")
    round294a = Path(request.round294a_dir or DEFAULT_ROUND294A)
    round294b = Path(request.round294b_dir or DEFAULT_ROUND294B)
    fit_end = int(request.fit_end_exclusive or request.strict_train_frames)
    split = json.loads((round294a / "round294a_split_boundaries.json").read_text())
    if int(request.fit_start) != 0 or fit_end != int(split["fit_end_exclusive"]):
        raise ValueError("Requested --fit-range must exactly match the audited Round294A fit split")
    options = _read_csv(round294a / "round294a_real_motion_options.csv")
    codebook = np.load(round294b / "round294b_selected_codebook.npz", allow_pickle=False)
    api = _legacy_modules()
    train_json = json.loads((request.source_scene / "transforms_train.json").read_text())
    mats = api["round295"].frames_to_matrices(train_json["frames"], source=request.person_id)
    fit_ids = np.asarray(codebook["fit_option_ids"], dtype=np.int64)
    excluded = set(int(value) for value in request.excluded_sentence_groups)
    excluded_frames: set[int] = set()
    if excluded:
        groups_path = round294a / "round294a_sentence_groups.csv"
        if not groups_path.is_file():
            raise FileNotFoundError(
                "whole-sentence-group pollution exclusion requires round294a_sentence_groups.csv"
            )
        for group in _read_csv(groups_path):
            if int(group["sentence_group_id"]) in excluded:
                excluded_frames.update(
                    range(int(group["start"]), int(group["end_exclusive"]))
                )
    if excluded:
        fit_ids = np.asarray(
            [value for value in fit_ids if int(options[int(value)]["sentence_group_id"]) not in excluded],
            dtype=np.int64,
        )
    selector_class = _policy_selector_class(api["round295"].ContinuousNativeSelector)
    selector = selector_class(
        mats, options, codebook["option_assignments"], fit_ids,
        request.source_scene / "torso_imgs", fit_end,
    )
    selector.amendment_forbidden_frames = set(int(value) for value in request.forbidden_neck_frames)
    selector.amendment_forbidden_frames.update(excluded_frames)
    selector.amendment_degenerate_channels = set(str(value) for value in request.degenerate_seam_channels)
    seam, seam_payload = _fit_policy_seam_thresholds(
        selector,
        percentile=99.5,
        reset_frames=request.transition_reset_frames,
        forbidden_neck_frames=request.forbidden_neck_frames,
        degenerate_channels=request.degenerate_seam_channels,
        excluded_memory_frames=excluded_frames,
    )
    blocks, descriptors, sequences = api["round295"].build_long_blocks(
        options, np.asarray(codebook["option_assignments"], dtype=np.int64), mats, fit_ids,
        (50, 75, 100, 125), 50, 125, 45.0,
    )
    if request.enforce_block_within_sentence_group:
        keep = [
            index
            for index, block in enumerate(blocks)
            if len(
                {
                    int(options[option_id]["sentence_group_id"])
                    for option_id in range(
                        int(block.start_option), int(block.stop_option_exclusive)
                    )
                }
            )
            == 1
        ]
        blocks = [replace(blocks[index], block_id=new_id) for new_id, index in enumerate(keep)]
        descriptors = np.asarray(descriptors, dtype=np.float64)[keep]
        sequences = [sequences[index] for index in keep]
        if not blocks:
            raise RuntimeError("No fit block remains after enforcing sentence/clip boundaries")
    if excluded_frames and any(
        set(range(int(block.start_frame), int(block.end_exclusive))) & excluded_frames
        for block in blocks
    ):
        raise RuntimeError("A rebuilt memory block overlaps an excluded sentence-group frame")
    rows = []
    family_coverage: Counter[str] = Counter()
    output_blocks: list[MemoryBlock] = []
    for block, descriptor, sequence in zip(blocks, descriptors, sequences):
        members = options[int(block.start_option):int(block.stop_option_exclusive)]
        families = Counter(str(row["family"]) for row in members)
        family_coverage.update(families)
        output_blocks.append(MemoryBlock(
            block_id=int(block.block_id), start_option=int(block.start_option),
            stop_option_exclusive=int(block.stop_option_exclusive), family_counts=dict(families),
            descriptor=np.asarray(descriptor), token_sequence=np.asarray(sequence),
            payload=NativePayload(int(block.start_frame), int(block.end_exclusive),
                                  request.source_scene / "transforms_train.json",
                                  request.source_scene / "torso_imgs"),
        ))
        rows.append({**asdict(block), "token_sequence": " ".join(str(int(x)) for x in sequence),
                     **{f"descriptor_{i}": float(x) for i, x in enumerate(descriptor)}})
    request.output_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with (request.output_dir / "person_long_block_library.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    (request.output_dir / "person_fit_p995_seam_thresholds.json").write_text(
        json.dumps(seam_payload, indent=2, sort_keys=True) + "\n"
    )
    blocks_by_start_option: dict[int, list[int]] = {}
    for block in blocks:
        blocks_by_start_option.setdefault(int(block.start_option), []).append(int(block.block_id))
    compatibility_cache: dict[int, list[tuple[int, dict[str, float], bool]]] = {}
    recurrent_ids, edges = api["round295b"].recurrent_block_ids(
        selector,
        seam,
        blocks,
        blocks_by_start_option,
        compatibility_cache,
        50,
        125,
    )
    reset_frames = sorted(set(int(value) for value in request.transition_reset_frames))
    if reset_frames:
        edges, recurrent_ids = filter_recurrent_edges_at_hard_resets(
            blocks, edges, recurrent_ids, reset_frames
        )
    edge_sources: list[int] = []
    edge_destinations: list[int] = []
    for source, destinations in sorted(edges.items()):
        for destination in sorted(destinations):
            edge_sources.append(int(source))
            edge_destinations.append(int(destination))
    np.savez_compressed(
        request.output_dir / "person_recurrent_graph.npz",
        edge_sources=np.asarray(edge_sources, dtype=np.int64),
        edge_destinations=np.asarray(edge_destinations, dtype=np.int64),
        recurrent_block_ids=np.asarray(sorted(recurrent_ids), dtype=np.int64),
    )
    (request.output_dir / "person_recurrent_graph_summary.json").write_text(
        json.dumps(
            {
                "schema_version": "plan_s_person_recurrent_graph_v1",
                "block_count": len(blocks),
                "edge_count": len(edge_sources),
                "recurrent_block_count": len(recurrent_ids),
                "all_edges_reference_existing_blocks": all(
                    0 <= value < len(blocks)
                    for value in [*edge_sources, *edge_destinations]
                ),
                "hard_clip_reset_frames": reset_frames,
                "cross_hard_clip_edge_count": sum(
                    sum(int(blocks[source].start_frame) >= boundary for boundary in reset_frames)
                    != sum(int(blocks[destination].start_frame) >= boundary for boundary in reset_frames)
                    for source, destination in zip(edge_sources, edge_destinations)
                ),
                "forbidden_transition_policy": seam_payload[
                    "forbidden_transition_policy"
                ],
                "degenerate_seam_channels": seam_payload[
                    "degenerate_seam_channels"
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return MotionMemory(
        person_id=request.person_id, split_source=str(round294a), fit_end_exclusive=fit_end,
        blocks=tuple(output_blocks), family_coverage=dict(family_coverage), source_hashes={},
        status="implemented_per_person_legacy_body_wrapper",
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _integer_intervals(values: Iterable[int]) -> list[list[int]]:
    ordered = sorted(set(map(int, values)))
    if not ordered:
        return []
    result: list[list[int]] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        result.append([start, previous])
        start = previous = value
    result.append([start, previous])
    return result


def _load_hashes(manifest_path: Path) -> dict[str, str]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes: dict[str, str] = {}
    for key in ("inputs", "input_hashes"):
        for name, value in payload.get(key, {}).items():
            if isinstance(value, Mapping):
                digest = value.get("sha256")
            else:
                digest = value
            if digest:
                hashes[str(name)] = str(digest)
    return hashes


def _parse_descriptor(row: Mapping[str, str]) -> np.ndarray:
    keys = sorted(
        (key for key in row if key.startswith("descriptor_")),
        key=lambda value: int(value.rsplit("_", 1)[1]),
    )
    if not keys:
        raise ValueError("Long-block row has no descriptor fields")
    return np.asarray([float(row[key]) for key in keys], dtype=np.float64)


def load_existing_macron_memory(
    *,
    round294a_dir: Path = DEFAULT_ROUND294A,
    round294b_dir: Path = DEFAULT_ROUND294B,
    round295b_dir: Path = DEFAULT_ROUND295B,
    source_scene: Path = DEFAULT_SOURCE_SCENE,
) -> MotionMemory:
    """Load the frozen Macron development memory without changing artifacts."""

    required = {
        "options": round294a_dir / "round294a_real_motion_options.csv",
        "splits": round294a_dir / "round294a_split_boundaries.json",
        "round294a_manifest": round294a_dir / "round294a_manifest.json",
        "round294b_manifest": round294b_dir / "round294b_manifest.json",
        "long_blocks": round295b_dir / "round295b_long_block_library.csv",
        "round295b_manifest": round295b_dir / "round295b_manifest.json",
        "camera": source_scene / "transforms_train.json",
        "torso": source_scene / "torso_imgs",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing frozen memory inputs: " + ", ".join(missing))

    options = _read_csv(required["options"])
    long_rows = _read_csv(required["long_blocks"])
    split = json.loads(required["splits"].read_text(encoding="utf-8"))
    fit_end = int(split["fit_end_exclusive"])
    blocks: list[MemoryBlock] = []
    aggregate_families: Counter[str] = Counter()
    for row in long_rows:
        start_option = int(row["start_option"])
        stop_option = int(row["stop_option_exclusive"])
        members = options[start_option:stop_option]
        if not members:
            raise ValueError(f"Block {row['block_id']} has no member options")
        family_counts = Counter(str(member["family"]) for member in members)
        aggregate_families.update(family_counts)
        start = int(row["start_frame"])
        stop = int(row["end_exclusive"])
        if not (0 <= start < stop <= fit_end):
            raise ValueError(f"Block {row['block_id']} is not fit-only")
        tokens = np.fromstring(str(row["token_sequence"]), dtype=np.int64, sep=" ")
        blocks.append(
            MemoryBlock(
                block_id=int(row["block_id"]),
                start_option=start_option,
                stop_option_exclusive=stop_option,
                family_counts=dict(family_counts),
                descriptor=_parse_descriptor(row),
                token_sequence=tokens,
                payload=NativePayload(
                    source_start=start,
                    source_stop=stop,
                    camera_source=required["camera"],
                    torso_source=required["torso"],
                ),
            )
        )
    if not blocks:
        raise ValueError("Frozen long-block library is empty")

    hashes: dict[str, str] = {}
    for key in ("round294a_manifest", "round294b_manifest", "round295b_manifest"):
        hashes.update(_load_hashes(required[key]))
    return MotionMemory(
        person_id="Macron",
        split_source="Round294A fit only; old test is development-only",
        fit_end_exclusive=fit_end,
        blocks=tuple(blocks),
        family_coverage=dict(aggregate_families),
        source_hashes=hashes,
        status="implemented_and_verified_legacy_artifact_wrapper",
    )


def write_vocabulary_report(memory: MotionMemory, output: Path) -> None:
    """Write the per-person one-page applicability report."""

    record = memory.vocabulary_record()
    lines = [
        f"# {memory.person_id} motion vocabulary",
        "",
        f"Status: `{record['status']}`",
        "",
        f"Fit-native long blocks: {record['block_count']}",
        "",
        "| Family | Option occurrences | Fraction |",
        "|---|---:|---:|",
    ]
    for family, values in record["family_coverage"].items():
        lines.append(
            f"| {family} | {values['option_occurrences']} | {values['fraction']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Camera translation and torso/neck are emitted only through the same native source block.",
            "Sparse or absent families limit applicability and must not be synthesized by extrapolation.",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def legacy_builder_api() -> dict[str, Any]:
    """Return legacy builder callables for the future multi-person build step.

    Importing through this function makes reuse explicit and avoids copying the
    Round294A geometry or Round295/295B compatibility implementation.
    """

    class LazyLegacyCallable:
        """Defer unrelated Torch/CUDA imports until a builder is actually called."""

        def __init__(self, module_name: str, function_name: str) -> None:
            self.module_name = str(module_name)
            self.function_name = str(function_name)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            if str(LEGACY_DIR) not in sys.path:
                pass
            function = getattr(importlib.import_module(self.module_name), self.function_name)
            return function(*args, **kwargs)

    return {
        "round294a_compute_pose_states": LazyLegacyCallable(
            "build_round294a_real_motion_options", "compute_pose_states"
        ),
        "round294a_segment_sentence_group": LazyLegacyCallable(
            "build_round294a_real_motion_options", "segment_sentence_group"
        ),
        "round295_build_long_blocks": LazyLegacyCallable(
            "run_round295_strict_long_block_selector", "build_long_blocks"
        ),
        "round295b_recurrent_block_ids": LazyLegacyCallable(
            "run_round295b_two_stage_long_block_selector", "recurrent_block_ids"
        ),
        "round295b_compatible_candidates": LazyLegacyCallable(
            "run_round295b_two_stage_long_block_selector", "compatible_candidates"
        ),
    }


def _legacy_modules() -> dict[str, Any]:
    if str(LEGACY_DIR) not in sys.path:
        pass
    try:
        import run_round295_strict_long_block_selector as round295
        import run_round295b_two_stage_long_block_selector as round295b
        import assemble_round294d3_continuous_native_decoder_qa as round294d3
    except ImportError as _e:
        raise ImportError("_legacy_modules needs older selector modules that are not part of this repository (train.sh and the entry programs do not use them)") from _e
    return {"round295": round295, "round295b": round295b, "round294d3": round294d3}


def family_counts_for_blocks(blocks: Iterable[MemoryBlock]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for block in blocks:
        counts.update(block.family_counts)
    return dict(counts)
