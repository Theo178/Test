"""
Scene-Chained Continuity Engine

Orchestrates scene-level sequential image generation with visual continuity.
Each shot is conditioned on the previous shot's image + prompt + the anchor image,
preventing face drift, lighting shifts, and environment resets.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Generator
import json


@dataclass
class SceneAnchor:
    """Visual anchor generated once per scene to enforce global consistency."""
    environment_description: str = ""
    lighting_conditions: str = ""
    time_of_day: str = ""
    mood: str = ""
    camera_style: str = ""
    color_palette: str = ""
    weather: str = ""
    cinematic_style: str = ""
    character_visual_locks: Dict[str, str] = field(default_factory=dict)
    prop_visual_locks: Dict[str, str] = field(default_factory=dict)
    location_visual_locks: Dict[str, str] = field(default_factory=dict)

    def to_prompt_block(self) -> str:
        """Convert anchor to a prompt text block for injection into image prompts."""
        lines = [
            "[SCENE ANCHOR CONTEXT]",
            f"Environment: {self.environment_description}",
            f"Lighting: {self.lighting_conditions}",
            f"Time of Day: {self.time_of_day}",
            f"Mood: {self.mood}",
            f"Camera Style: {self.camera_style}",
            f"Color Palette: {self.color_palette}",
            f"Weather: {self.weather}",
            f"Cinematic Style: {self.cinematic_style}",
        ]

        if self.character_visual_locks:
            lines.append("\n[CHARACTER VISUAL LOCKS]")
            for name, desc in self.character_visual_locks.items():
                lines.append(f"- {name}: {desc}")

        if self.location_visual_locks:
            lines.append("\n[LOCATION VISUAL LOCKS]")
            for name, desc in self.location_visual_locks.items():
                lines.append(f"- {name}: {desc}")

        if self.prop_visual_locks:
            lines.append("\n[PROP VISUAL LOCKS]")
            for name, desc in self.prop_visual_locks.items():
                lines.append(f"- {name}: {desc}")

        lines.append("\n[ANCHOR AUTHORITY] This scene anchor is the visual authority for the entire scene; all shots must match its lighting, style, and environment.")
        return "\n".join(lines)


@dataclass
class VisualState:
    """Visual state extracted from a generated shot prompt for continuity tracking."""
    camera_angle: str = ""
    lighting_style: str = ""
    lighting_temperature: str = ""
    character_positions: str = ""
    costume_state: str = ""
    emotional_tone: str = ""
    prop_positions: str = ""
    color_grading: str = ""
    depth_of_field: str = ""
    framing_style: str = ""

    def to_prompt_block(self) -> str:
        """Convert visual state to a prompt text block."""
        lines = [
            "[PREVIOUS SHOT VISUAL STATE]",
            f"Camera Angle: {self.camera_angle}",
            f"Lighting: {self.lighting_style} ({self.lighting_temperature})",
            f"Character Positions: {self.character_positions}",
            f"Costume State: {self.costume_state}",
            f"Emotional Tone: {self.emotional_tone}",
            f"Props: {self.prop_positions}",
            f"Color Grading: {self.color_grading}",
            f"Depth of Field: {self.depth_of_field}",
            f"Framing: {self.framing_style}",
        ]
        return "\n".join(lines)


@dataclass
class ShotResult:
    """Result of generating a single shot in the chain."""
    shot_index: int
    prompt: str
    image_url: str
    visual_state: Optional[VisualState] = None
    image_path: str = ""  # Absolute path on disk for use as conditioning input


class SceneGenerationController:
    """
    Orchestrates sequential scene generation with visual continuity.
    
    Flow:
      1. Generate SceneAnchor (once per scene)
      2. Generate Shot 1 (baseline) with anchor + entity refs
      3. For each subsequent shot, condition on previous shot + anchor
    """

    def __init__(self, processor, db):
        """
        Args:
            processor: AIScriptProcessor instance
            db: DBManager instance
        """
        self.processor = processor
        self.db = db

    def generate_scene(
        self, scene_id: int, prompts: List[str], project_id: Optional[str] = None
    ) -> Generator[dict, None, None]:
        """
        Generate all shots for a scene sequentially with chaining.
        
        Yields event dicts for SSE streaming:
          {"type": "anchor_generating"}
          {"type": "anchor_complete"}
          {"type": "progress", "shot_index": 1, "total_shots": 5, "status": "generating"}
          {"type": "shot_complete", "shot_index": 1, "image_url": "...", "prompt": "..."}
          {"type": "error", "shot_index": 1, "message": "..."}
          {"type": "complete", "total_shots": 5}
        """
        from services.alias_resolver import AliasResolver

        pid = project_id or self.db.get_default_project_id()
        total_shots = len(prompts)
        scene = self.db.get_scene(scene_id, project_id=pid)
        bible = self.db.get_bible(project_id=pid)

        # --- Step 1: Generate Scene Anchor ---
        yield {"type": "anchor_generating"}

        scene_context = {
            "heading": scene.heading,
            "characters": scene.characters,
            "props": scene.props,
            "environment": scene.environment,
            "scene_content": scene.content,
        }

        try:
            anchor = self.processor.generate_scene_anchor(scene_context, bible)
        except Exception as e:
            print(f"[SCENE_CHAIN] Anchor generation failed: {e}")
            anchor = SceneAnchor()

        yield {"type": "anchor_complete"}

        # --- Build Unified Scene Reference Bundle ---
        # Canonical identity: resolve scene character names to canonical, then lookup reference path
        scene_reference_bundle = {
            "characters": {},
            "props": {},
            "location": None
        }

        alias_resolver_bundle = AliasResolver()
        characters_with_photos = self.db.get_all_characters_with_photos(project_id=pid)
        alias_map, canonical_to_db_keys = alias_resolver_bundle.build_canonical_identity_mapping(
            characters_with_photos
        )

        # 1. Characters: resolve each scene character to canonical, then get path (try canonical then identity keys)
        for char_name in scene.characters:
            canonical = alias_resolver_bundle.resolve_name_to_canonical(
                char_name, characters_with_photos
            )
            if canonical:
                def _get_photo_path(name: str):
                    return self.db.get_character_photo_path(name, project_id=pid)
                path = AliasResolver.get_reference_path_for_canonical(
                    canonical, canonical_to_db_keys, _get_photo_path
                )
                if path:
                    scene_reference_bundle["characters"][canonical] = path

        # 2. Props: same reference store; resolved lookup (case-insensitive) for aliases
        for prop_name in scene.props:
            path = self.db.get_reference_path_resolved(prop_name, project_id=pid)
            if path:
                scene_reference_bundle["props"][prop_name] = path

        # 3. Location: reference defines environment layout; resolved lookup
        loc_path = self.db.get_reference_path_resolved(scene.location, project_id=pid)
        if loc_path:
            scene_reference_bundle["location"] = loc_path

        print(f"[SCENE_CHAIN] Reference Bundle: {scene_reference_bundle}")

        # --- Sequential shot generation ---
        shot_results: List[ShotResult] = []
        anchor_image_path: Optional[str] = None  # Shot 1's image path
        alias_resolver = AliasResolver()
        # Resolve prompt to canonicals using full names_with_photos so "Cal" -> "Cal Hockley" etc.
        for idx, prompt in enumerate(prompts):
            shot_num = idx + 1
            yield {
                "type": "progress",
                "shot_index": shot_num,
                "total_shots": total_shots,
                "status": "generating",
            }

            try:
                # --- Resolve Per-Shot References from Bundle ---
                # Explicit @character:/@location:/@prop: markers take priority; else alias resolution
                current_shot_references = []
                markers = AliasResolver.extract_entity_markers(prompt)

                # A. Characters: @character:Name first, then alias resolution
                if markers["character"]:
                    for name in markers["character"]:
                        canonical = alias_resolver.resolve_name_to_canonical(name, characters_with_photos) or name
                        path = scene_reference_bundle["characters"].get(canonical)
                        if path:
                            current_shot_references.append(path)
                else:
                    matched_characters = alias_resolver.resolve_characters_in_prompt(
                        prompt, characters_with_photos
                    )
                    for canonical in matched_characters:
                        path = scene_reference_bundle["characters"].get(canonical)
                        if path:
                            current_shot_references.append(path)

                # B. Props: include ALL scene prop references every shot (persist across scene)
                for prop_path in scene_reference_bundle["props"].values():
                    current_shot_references.append(prop_path)

                # C. Location: include every shot so environment layout persists across scene
                if scene_reference_bundle["location"]:
                    current_shot_references.append(scene_reference_bundle["location"])

                print(f"[SCENE_CHAIN] Shot {shot_num} References: {len(current_shot_references)} images")

                if shot_num == 1:
                    # --- Shot 1: Baseline with anchor context ---
                    image_url = self.processor.generate_chained_image(
                        prompt=prompt,
                        reference_image_paths=current_shot_references,
                        scene_anchor=anchor,
                        previous_visual_state=None,
                        previous_prompt=None,
                        previous_shot_image_path=None,
                        anchor_image_path=None,
                        project_id=pid,
                    )
                else:
                    # --- Shot 2+: Conditioned on previous + anchor ---
                    prev = shot_results[-1]

                    image_url = self.processor.generate_chained_image(
                        prompt=prompt,
                        reference_image_paths=current_shot_references,
                        scene_anchor=anchor,
                        previous_visual_state=prev.visual_state,
                        previous_prompt=prev.prompt,
                        previous_shot_image_path=prev.image_path,
                        anchor_image_path=anchor_image_path if shot_num >= 3 else None,
                        project_id=pid,
                    )

                # Convert URL to disk path for use as conditioning input
                import os
                image_disk_path = ""
                if image_url and image_url.startswith("/generated_images/"):
                    image_disk_path = os.path.join(
                        os.getcwd(), image_url.lstrip("/").replace("/", os.sep)
                    )

                # Extract visual state from prompt
                visual_state = self.processor.extract_visual_state(prompt)

                result = ShotResult(
                    shot_index=shot_num,
                    prompt=prompt,
                    image_url=image_url,
                    visual_state=visual_state,
                    image_path=image_disk_path,
                )
                shot_results.append(result)

                # Store Shot 1's path as anchor image
                if shot_num == 1:
                    anchor_image_path = image_disk_path

                yield {
                    "type": "shot_complete",
                    "shot_index": shot_num,
                    "total_shots": total_shots,
                    "image_url": image_url,
                    "prompt": prompt,
                }

            except Exception as e:
                print(f"[SCENE_CHAIN] Shot {shot_num} failed: {e}")
                import traceback
                traceback.print_exc()

                # Create a placeholder result so the chain can continue
                shot_results.append(ShotResult(
                    shot_index=shot_num,
                    prompt=prompt,
                    image_url="",
                    visual_state=VisualState(),
                    image_path="",
                ))

                yield {
                    "type": "error",
                    "shot_index": shot_num,
                    "total_shots": total_shots,
                    "message": str(e),
                }

        yield {"type": "complete", "total_shots": total_shots}
