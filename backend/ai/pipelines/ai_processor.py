"""
AI-Powered Script Processor
Uses Gemini API to intelligently parse scripts, split scenes, and extract entities.
"""

import base64
import csv
import json
import logging
import mimetypes
import os
import re
import uuid
from dataclasses import dataclass
from io import StringIO
from typing import Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from utils.gemini_retry import retry_gemini_call
from utils.prompt_safety import soften_prompt_for_safety

logger = logging.getLogger(__name__)

# Model name constants
TEXT_MODEL = "gemini-2.5-flash"
IMAGE_MODEL = "gemini-2.5-flash-image"

# Number of logical retries for every Gemini API call (text, image, etc.)
GEMINI_RETRIES = 3


@dataclass
class SceneData:
    """Complete scene information with extracted entities."""
    scene_number: int
    heading: str
    location: str
    time_of_day: str
    int_ext: str
    characters: List[str]  # Full character names with context
    props: List[str]
    environment: List[str]
    content: str
    summary: str
    recommended_shots: int = 5


class AIScriptProcessor:
    """Process movie scripts using AI to split scenes and extract entities."""

    def __init__(
        self,
        gemini_api_key: str = "",
        gemini_key_pool=None,
        gemini_image_api_key: str = "",
        gemini_image_key_pool=None,
    ):
        """
        Initialize with Gemini API key(s) for text and optionally dedicated key(s) for image generation.
        - gemini_api_key / gemini_key_pool: used for script parsing, bible, shot prompts, recommendations.
        - gemini_image_api_key / gemini_image_key_pool: used only for image generation (generate_image, generate_chained_image).
          If not provided, image generation falls back to the text key/pool.
        """
        self._key_pool = gemini_key_pool if (gemini_key_pool and not gemini_key_pool.is_empty()) else None
        if self._key_pool:
            self.client = None
        else:
            self.client = genai.Client(api_key=gemini_api_key or "")
        self.model_name = TEXT_MODEL

        # Dedicated image key/pool: used only for image generation so keys don't switch mid-run
        self._image_key_pool = gemini_image_key_pool if (gemini_image_key_pool and not gemini_image_key_pool.is_empty()) else None
        self._image_client = genai.Client(api_key=gemini_image_api_key) if (gemini_image_api_key and not self._image_key_pool) else None

    def _get_client(self, api_key: str):
        """Return a genai.Client for the given key."""
        return genai.Client(api_key=api_key)

    def _call_with_fallback(self, fn):
        """
        Call fn(client) with one client from the text pool. On failure, try next key.
        Wrapped with generic retry: up to GEMINI_RETRIES retries with exponential backoff for transient errors (503, 429, etc.).
        """
        def attempt():
            if not self._key_pool:
                return fn(self.client)
            last_exc = None
            for key in self._key_pool.fallback_iter():
                try:
                    client = self._get_client(key)
                    return fn(client)
                except Exception as e:
                    last_exc = e
                    logger.warning("[Gemini] Request failed with key ...%s, trying next key: %s", key[-8:] if key else "", e)
            if last_exc:
                raise last_exc
            raise RuntimeError("No API keys available")
        return retry_gemini_call(attempt, max_retries=GEMINI_RETRIES)

    def _call_image_with_fallback(self, fn):
        """
        Call fn(client) with the dedicated image key/pool only. Used for generate_image and generate_chained_image.
        Wrapped with generic retry: up to GEMINI_RETRIES retries with exponential backoff for transient errors.
        """
        def attempt():
            if self._image_key_pool:
                last_exc = None
                for key in self._image_key_pool.fallback_iter():
                    try:
                        client = self._get_client(key)
                        return fn(client)
                    except Exception as e:
                        last_exc = e
                        logger.warning("[Gemini Image] Request failed with key ...%s, trying next: %s", key[-8:] if key else "", e)
                if last_exc:
                    raise last_exc
                raise RuntimeError("No image API keys available")
            if self._image_client:
                return fn(self._image_client)
            return self._call_with_fallback(fn)
        return retry_gemini_call(attempt, max_retries=GEMINI_RETRIES)
    
    def process_script(self, script_text: str) -> List[SceneData]:
        """
        Process script with AI - split scenes and extract entities.
        For large scripts: chunk by scene boundaries and parse incrementally.
        Failures in one scene are logged; execution continues. Never throws for partial failure.
        """
        cleaned_script = self._clean_script(script_text)
        chunks = self._split_script_into_scene_chunks(cleaned_script)

        if chunks:
            return self._process_script_incremental(cleaned_script, chunks)
        return self._process_script_single_call(cleaned_script)

    def _split_script_into_scene_chunks(self, script_text: str) -> List[Tuple[int, str]]:
        """
        Split script by scene headings (INT./EXT./INT/EXT.) for safe chunked processing.
        Returns list of (scene_number, chunk_text). Empty if no headings found.
        """
        # Match line starts that look like scene headings (case-insensitive)
        pattern = r"\n(?=\s*(?:INT\.|EXT\.|INT/EXT\.)\s+)"
        parts = re.split(pattern, script_text, flags=re.IGNORECASE)
        chunks = []
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            # Skip preamble (text before first INT/EXT heading)
            if i == 0 and not re.search(r"^\s*(?:INT\.|EXT\.|INT/EXT\.)\s+", part, re.IGNORECASE | re.MULTILINE):
                continue
            chunks.append((len(chunks) + 1, part))
        return chunks

    def _process_script_incremental(
        self, _full_script: str, chunks: List[Tuple[int, str]]
    ) -> List[SceneData]:
        """Parse each scene chunk independently. Log errors; do not throw."""
        scenes = []
        for scene_number, chunk_text in chunks:
            try:
                prompt = self._build_single_scene_prompt(chunk_text)
                response = self._call_with_fallback(
                    lambda c, p=prompt: c.models.generate_content(model=self.model_name, contents=p)
                )
                data = self._parse_single_scene_response(response.text)
                if not data:
                    logger.warning(
                        "[process_script] Scene %s: parse returned empty, skipping", scene_number
                    )
                    continue
                scene = SceneData(
                    scene_number=scene_number,
                    heading=data.get("heading", "Unknown"),
                    location=data.get("location", "Unknown"),
                    time_of_day=data.get("time_of_day", "Unknown"),
                    int_ext=data.get("int_ext", "Unknown"),
                    characters=data.get("characters", []),
                    props=data.get("props", []),
                    environment=data.get("environment", []),
                    content=data.get("content", ""),
                    summary=data.get("summary", ""),
                    recommended_shots=data.get("recommended_shots", 5),
                )
                scenes.append(scene)
            except Exception as e:
                logger.exception(
                    "[process_script] Scene %s failed (skipping): %s", scene_number, e
                )
        return scenes

    def _build_single_scene_prompt(self, chunk_text: str) -> str:
        """Prompt for extracting a single scene as one JSON object."""
        return f"""Analyze this single scene from a movie script and extract its information.

Extract:
1. **heading**: Full scene slugline (e.g., "INT. COFFEE SHOP - DAY")
2. **location**: Specific location name
3. **time_of_day**: DAY, NIGHT, MORNING, EVENING, etc.
4. **int_ext**: INTERIOR, EXTERIOR, or INT/EXT
5. **characters**: Full character names (human characters only)
6. **props**: Physical objects used in the scene
7. **environment**: Set elements, furniture, features
8. **content**: The scene dialogue and action
9. **summary**: Brief description of what happens
10. **recommended_shots**: Suggested number of shots (integer, default 5)

Return ONLY a single JSON object (no array), no other text:
{{
  "heading": "INT. LOCATION - TIME",
  "location": "Location Name",
  "time_of_day": "DAY",
  "int_ext": "INTERIOR",
  "characters": ["Name1", "Name2"],
  "props": ["prop1"],
  "environment": ["element1"],
  "content": "Full scene content...",
  "summary": "What happens.",
  "recommended_shots": 5
}}

Scene to analyze:
{chunk_text}

Return ONLY the JSON object."""

    def _parse_single_scene_response(self, response_text: str) -> Optional[Dict]:
        """Parse single-scene JSON object. Returns None on failure; does not throw."""
        cleaned = response_text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        try:
            out = json.loads(cleaned)
            return out if isinstance(out, dict) else None
        except json.JSONDecodeError as e:
            logger.warning("[process_script] Single-scene JSON parse failed: %s", e)
            return None

    def _process_script_single_call(self, cleaned_script: str) -> List[SceneData]:
        """Original single-call flow for scripts with no detected scene headings."""
        try:
            prompt = self._build_processing_prompt(cleaned_script)
            response = self._call_with_fallback(
                lambda c, p=prompt: c.models.generate_content(model=self.model_name, contents=p)
            )
            scenes_data = self._parse_ai_response(response.text)
            scenes = []
            for i, data in enumerate(scenes_data, 1):
                scene = SceneData(
                    scene_number=i,
                    heading=data.get("heading", "Unknown"),
                    location=data.get("location", "Unknown"),
                    time_of_day=data.get("time_of_day", "Unknown"),
                    int_ext=data.get("int_ext", "Unknown"),
                    characters=data.get("characters", []),
                    props=data.get("props", []),
                    environment=data.get("environment", []),
                    content=data.get("content", ""),
                    summary=data.get("summary", ""),
                    recommended_shots=data.get("recommended_shots", 5),
                )
                scenes.append(scene)
            return scenes
        except Exception as e:
            logger.exception("[process_script] Single-call processing failed: %s", e)
            return []
    
    def _clean_script(self, script_text: str) -> str:
        """Remove page numbers and unwanted formatting."""
        lines = script_text.split('\n')
        cleaned = []
        prev_blank = False
        
        for line in lines:
            # Skip page numbers and markers
            if re.match(r'^\s*\d+\s*$', line):
                continue
            if re.match(r'^Page \d+', line):
                continue
            if re.match(r'^\s*\(?\s*CONTINUED\s*\)?\s*$', line, re.IGNORECASE):
                continue
            
            is_blank = not line.strip()
            if is_blank and prev_blank:
                continue
            
            cleaned.append(line)
            prev_blank = is_blank
        
        return '\n'.join(cleaned)
    
    def _build_processing_prompt(self, script_text: str) -> str:
        """Build comprehensive prompt for AI processing."""
        return f"""Analyze this movie script and extract complete scene information.

For each scene, identify and extract:

1. **Scene Heading**: The full scene slugline (e.g., "INT. COFFEE SHOP - DAY")
2. **Location**: Specific location name (e.g., "Coffee Shop", "David's Office")
3. **Time of Day**: DAY, NIGHT, MORNING, EVENING, etc.
4. **Int/Ext**: INTERIOR, EXTERIOR, or INT/EXT
5. **Characters**: Full character names with context (e.g., "David Morgan" not just "DAVID", "Detective James Rodriguez" not just "RODRIGUEZ"). Include human characters only, no letters or abbreviations.
6. **Props**: All physical objects mentioned or used in the scene (phones, briefcases, weapons, documents, etc.)
7. **Environment**: Set elements, furniture, architectural features (windows, desk, walls, lighting, etc.)
8. **Content**: The actual scene dialogue and action
9. **Summary**: Brief description of what happens in the scene

IMPORTANT for Characters:
- Use FULL NAMES when possible (e.g., "Sarah Chen" instead of just "Sarah")
- If a character is introduced with a full name, use that consistently
- Include titles/roles if relevant (e.g., "Detective Rodriguez", "Ms. Chen")
- Only list HUMAN characters, not voice-overs or letters being read
- If name appears in multiple forms, use the most complete version

Return ONLY a JSON array like this:
[
  {{
    "heading": "INT. LOCATION - TIME",
    "location": "Location Name",
    "time_of_day": "DAY/NIGHT/etc",
    "int_ext": "INTERIOR/EXTERIOR/INT_EXT",
    "characters": ["Full Character Name 1", "Full Character Name 2"],
    "props": ["prop1", "prop2"],
    "environment": ["element1", "element2"],
    "content": "Full scene content with dialogue and action",
    "summary": "What happens in this scene",
    "recommended_shots": 5
  }}
]

Script to analyze:
{script_text}

Return ONLY the JSON array, no additional text or formatting."""
    
    def _parse_ai_response(self, response_text: str) -> List[Dict]:
        """Parse AI JSON response."""
        # Clean markdown code blocks if present
        cleaned = response_text.strip()
        if cleaned.startswith('```json'):
            cleaned = cleaned[7:]
        elif cleaned.startswith('```'):
            cleaned = cleaned[3:]
        if cleaned.endswith('```'):
            cleaned = cleaned[:-3]
        
        cleaned = cleaned.strip()
        
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse AI response: {str(e)}\nResponse: {cleaned[:500]}")
    
    def export_to_json(self, scenes: List[SceneData]) -> str:
        """Export scenes to JSON format."""
        data = []
        for scene in scenes:
            data.append({
                'scene_number': scene.scene_number,
                'heading': scene.heading,
                'location': scene.location,
                'time_of_day': scene.time_of_day,
                'int_ext': scene.int_ext,
                'characters': scene.characters,
                'props': scene.props,
                'environment': scene.environment,
                'content': scene.content,
                'summary': scene.summary,
                'recommended_shots': scene.recommended_shots
            })
        return json.dumps(data, indent=2)
    
    def export_to_csv(self, scenes: List[SceneData]) -> str:
        """Export scenes to CSV format."""
        output = StringIO()
        writer = csv.writer(output)
        
        writer.writerow([
            'Scene', 'Heading', 'Location', 'Time', 'Int/Ext',
            'Characters', 'Props', 'Environment', 'Summary'
        ])
        
        for scene in scenes:
            writer.writerow([
                scene.scene_number,
                scene.heading,
                scene.location,
                scene.time_of_day,
                scene.int_ext,
                '; '.join(scene.characters),
                '; '.join(scene.props),
                '; '.join(scene.environment),
                scene.summary
            ])
        
        return output.getvalue()
    
    def export_to_text(self, scenes: List[SceneData]) -> str:
        """Export scenes to formatted text."""
        lines = []
        lines.append("="*80)
        lines.append("MOVIE SCRIPT BREAKDOWN")
        lines.append("="*80)
        
        for scene in scenes:
            lines.append(f"\n{'='*80}")
            lines.append(f"SCENE {scene.scene_number}")
            lines.append(f"{scene.heading}")
            lines.append(f"{'='*80}")
            lines.append(f"Location: {scene.location}")
            lines.append(f"Time: {scene.time_of_day}")
            lines.append(f"Type: {scene.int_ext}")
            
            lines.append(f"\nCharacters ({len(scene.characters)}):")
            for char in scene.characters:
                lines.append(f"  • {char}")
            
            lines.append(f"\nProps ({len(scene.props)}):")
            for prop in scene.props:
                lines.append(f"  • {prop}")
            
            lines.append(f"\nEnvironment ({len(scene.environment)}):")
            for env in scene.environment:
                lines.append(f"  • {env}")
            
            lines.append(f"\nSummary:")
            lines.append(f"  {scene.summary}")
            lines.append("")
        
        return '\n'.join(lines)
    
    def get_production_summary(self, scenes: List[SceneData]) -> Dict:
        """Generate production statistics. Characters deduplicated (e.g. Rose/ROSE/Old Rose -> one)."""
        from utils.aggregator import deduplicate_character_names
        all_characters = set()
        all_props = set()
        all_locations = set()
        int_count = 0
        night_count = 0

        for scene in scenes:
            all_characters.update(scene.characters)
            all_props.update(scene.props)
            all_locations.add(scene.location)

            if "INT" in scene.int_ext.upper():
                int_count += 1

            time_upper = scene.time_of_day.upper()
            if any(t in time_upper for t in ["NIGHT", "EVENING"]):
                night_count += 1

        deduped_characters = deduplicate_character_names(list(all_characters))
        return {
            'total_scenes': len(scenes),
            'total_characters': len(deduped_characters),
            'characters': deduped_characters,
            'total_props': len(all_props),
            'props': sorted(list(all_props)),
            'total_locations': len(all_locations),
            'locations': sorted(list(all_locations)),
            'interior_scenes': int_count,
            'night_scenes': night_count
        }

    def generate_bible(self, script_text: str) -> Dict:
        """
        Analyze script to create a 'Visual Bible' of characters and locations.
        This ensures global consistency across all generated shots.
        """
        prompt = """
        Analyze the following script and create a 'Visual Bible' for the main characters and key locations.
        
        TASK:
        1. Identify the Main Characters. For each, extract or infer a strict visual description (Age, Ethnicity, Hair, Key Clothing, Distinctive Features).
        2. Identify Key Locations. For each, describe the visual style (Lighting, Architecture, Atmosphere, Color Palette).
        
        CRITICAL: 
        - If describing a character, Be specific (e.g. "John: 40s, weary face, grey stubble, black leather jacket").
        - If describing a location, Be atmospheric (e.g. "The Bar: Smoky, neon blue lighting, cracked tile floor").
        
        OUTPUT JSON FORMAT:
        {
            "characters": {
                "CHARACTER_NAME": "Visual Description...",
                "CHARACTER_NAME_2": "Visual Description..."
            },
            "locations": {
                "LOCATION_NAME": "Visual Description..."
            }
        }
        
        Script:
        """ + script_text[:15000] # Limit context window if needed, but for now send as much as reasonable
        # Note: Ideally we summarize first, but for MVP we send directly.
        contents_bible = prompt + "\n\nReturn ONLY valid JSON."
        try:
            response = self._call_with_fallback(
                lambda c, cnt=contents_bible: c.models.generate_content(model=self.model_name, contents=cnt)
            )
            text = response.text.strip()
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                text = match.group(0)
            return json.loads(text)
        except Exception as e:
            logger.error("[generate_bible] Failed: %s", e)
            return {"characters": {}, "locations": {}}

    def _parse_json_array_of_strings_fallback(self, text: str) -> List[str]:
        """
        Extract list of double-quoted strings from a JSON array when json.loads fails
        (e.g. unescaped quotes or commas inside prompt strings). Handles \\, \\", and
        unescaped " inside strings (treats " as end only when followed by comma/bracket).
        """
        result: List[str] = []
        i = 0
        n = len(text)

        def skip_whitespace_comma(pos: int) -> int:
            while pos < n and text[pos] in ' \t\n\r,':
                pos += 1
            return pos

        while i < n and text[i] != '[':
            i += 1
        if i >= n:
            return result
        i += 1
        i = skip_whitespace_comma(i)
        while i < n and text[i] == '"':
            i += 1
            cur: List[str] = []
            while i < n:
                if text[i] == '\\':
                    i += 1
                    if i < n:
                        if text[i] == 'n':
                            cur.append('\n')
                        elif text[i] == 't':
                            cur.append('\t')
                        elif text[i] == 'r':
                            cur.append('\r')
                        elif text[i] == '"':
                            cur.append('"')
                        else:
                            cur.append(text[i])
                        i += 1
                    continue
                if text[i] == '"':
                    # End of string only if followed by comma, ], or end (handles unescaped " inside)
                    j = i + 1
                    j = skip_whitespace_comma(j)
                    if j >= n or text[j] == ']' or (j < n and text[j] == ','):
                        i = j
                        result.append(''.join(cur))
                        break
                    cur.append('"')
                    i += 1
                    continue
                cur.append(text[i])
                i += 1
            else:
                if cur:
                    result.append(''.join(cur))
                break
            i = skip_whitespace_comma(i)
        return result

    def generate_shot_prompts(self, scene_context: Dict, num_shots: int, bible: Dict = None) -> List[str]:
        """
        Generate detailed, director-style shot prompts for a scene.
        """
        prompt = f"""
        Act as an obsessive **Production Designer** and **Director of Photography** working on a high-budget film.
        Your goal is to translate a script scene into a set of highly detailed prompts that will produce **realistic, live-action photographic** images (like real film stills or documentary frames). Every prompt must ask for photorealistic, real-world look—natural skin texture, real materials, natural lighting—no cartoon, illustration, or CGI style.
        
        **CRITICAL INSTRUCTION**: You must adhere strictly to the script details. If the script says "red tie", the prompt MUST say "red tie". Do not hallucinate conflicts, but you may infer logical visual details to enhance realism (e.g., if "rainy night", infer "wet pavement, reflections").

        SCENE CONTEXT:
        Heading: {scene_context.get('heading')}
        Characters: {', '.join(scene_context.get('characters', []))}
        Props: {', '.join(scene_context.get('props', []))}
        Environment: {', '.join(scene_context.get('environment', []))}
        Content (Script Source): "{scene_context.get('scene_content')}"
        
        TASK:
        Break this scene down into exactly {num_shots} chronological shots.
        
        STEP 1: Define the **VISUAL ANCHOR** (Mental Step)
        - Consult the GLOBAL SCRIPT BIBLE for character and location definitions.
        - SCRIPT BIBLE DATA: {json.dumps(bible, indent=2) if bible else "Not available"}
        - Extract every specific visual detail from the script (colors, clothes, lighting, textures).
        - Establish the consistent look (e.g., "John: 30s, rugged, scar on left cheek, wearing dirty flannel shirt").
        - This anchor MUST be applied to every shot.
        
        STEP 2: Generate Prompts
        For each shot, write a prompt that includes:
        1.  **Composition**: Camera angle, lens type (e.g., Anamorphic, 85mm), depth of field.
        2.  **Subject**: The character/action, described using the Visual Anchor details.
        3.  **Environment**: The setting, lighting, and atmosphere, described using the Visual Anchor details.
        4.  **Minute Details**: Specific textures (e.g., "rust on the door handle", "sweat beading on forehead", "frayed fabric", "real skin pores", "natural fabric weave").
        5.  **Tech Specs**: Every prompt must end with realism cues such as: "Live-action photograph, photorealistic, real skin texture, natural lighting, 8K, cinematic. No cartoon or CGI."
        
        OUTPUT FORMAT:
        Return ONLY a JSON array of strings. Use valid JSON: escape any double-quote inside a string with backslash (e.g. \\").
        
        Example JSON Output:
        [
            "Low angle, wide shot, 35mm film lens. INT. ABANDONED WAREHOUSE. Dust motes in harsh moonlight through broken windows. Detective Miller (trench coat, fedora, stubble) stands motionless, tarnished silver revolver. Metal gleams with oil. Cold, silent. Live-action photograph, photorealistic, real skin and materials, natural lighting, 8K, cinematic. No cartoon or CGI.",
            "Extreme close-up on Miller's eyes. Real skin texture, pores, reflection of moon in iris. He blinks slowly. Background soft bokeh of warehouse shadows. 85mm lens. Live-action photograph, photorealistic, natural lighting. No illustration or CGI."
        ]
        """
        
        
        try:
            response = self._call_with_fallback(
                lambda c, p=prompt: c.models.generate_content(model=self.model_name, contents=p)
            )
            # Robust parsing for JSON array (model sometimes returns malformed JSON: unescaped quotes, etc.)
            text = response.text.strip()
            # Find JSON array pattern [ ... ]
            match = re.search(r'\[.*\]', text, re.DOTALL)
            if match:
                text = match.group(0)
            if text.startswith('```json'):
                text = text[7:]
            elif text.startswith('```'):
                text = text[3:]
            if text.endswith('```'):
                text = text[:-3]
            text = text.strip()
            # Fix trailing comma in array (invalid in strict JSON): ["a", "b", ] -> ["a", "b"]
            text = re.sub(r',\s*\]', ']', text)
            text = re.sub(r',\s*\}', '}', text)

            try:
                return json.loads(text)
            except json.JSONDecodeError as je:
                # Fallback: extract double-quoted strings from array (handles unescaped " inside prompts)
                recovered = self._parse_json_array_of_strings_fallback(text)
                if recovered:
                    logger.info("[generate_shot_prompts] Recovered %d prompts from malformed JSON", len(recovered))
                    return recovered
                raise je

        except Exception as e:
            logger.warning("[generate_shot_prompts] Parse failed: %s", e)
            raise ValueError(f"Error generating shots: {str(e)}") from e

    def _load_reference_image(self, file_path: str):
        """
        Load a reference image from disk and convert to Gemini API format.
        Returns a Part object with inline_data.
        """
        if not os.path.exists(file_path):
            logger.warning("[_load_reference_image] Image not found: %s", file_path)
            return None

        try:
            with open(file_path, 'rb') as f:
                image_bytes = f.read()

            # Determine MIME type
            mime_type, _ = mimetypes.guess_type(file_path)
            if not mime_type:
                mime_type = "image/jpeg"  # Default

            # Create Part with inline_data
            from google.genai.types import Part
            return Part.from_bytes(data=image_bytes, mime_type=mime_type)
        except Exception as e:
            logger.error("[_load_reference_image] Error loading %s: %s", file_path, e)
            return None
    
    def _wrap_prompt(self, user_prompt: str, has_reference: bool = False, num_references: int = 1) -> str:
        """
        Wraps the user prompt with clear instructions for identity preservation.
        Character references: use ONLY facial traits (face, skin, age) from the reference; costume comes from the scene.
        """
        if has_reference:
            people_text = "people" if num_references > 1 else "person"
            images_text = "images show" if num_references > 1 else "image shows"

            system_instructions = (
                f"[Character Consistency - Face-Only Reference]\\n\\n"
                f"The reference {images_text} the {people_text} who must appear in the generated image. "
                f"Use the reference ONLY for identity (face); do NOT copy clothing or outfit from the reference.\\n\\n"
                "FROM REFERENCE (use these only – facial traits for identity):\\n"
                "- FACE: Match the reference exactly – face shape, eyes, nose, mouth, bone structure, facial features. This is the identity anchor.\\n"
                "- SKIN TONE: Match the reference exactly.\\n"
                "- AGE: Preserve the exact apparent age from the reference in every shot (e.g. child must stay child). Do not age up or age down.\\n"
                "- HAIR: Match style, color, and length from the reference (for character recognition).\\n"
                "- Identity and age must remain consistent across all shots; same reference = same person, same age.\\n\\n"
                "NOT FROM REFERENCE (ignore clothing/dress in the reference):\\n"
                "- CLOTHING / COSTUME / OUTFIT: Do NOT copy from the reference image. The scene description and script define what the character wears in each shot. Dress the character according to the SCENE DESCRIPTION only.\\n"
                "- The reference may show different attire (e.g. passport photo, different scene); always use the current scene’s costume description for what they wear.\\n\\n"
                "Other reference types:\\n"
                "- LOCATIONS: Use the reference as the structural layout baseline. Maintain architectural consistency.\\n"
                "- PROPS: Use the reference as the object design. Maintain scale and detailing.\\n"
                "- CONTINUITY: If multiple references are provided, preserve each face/identity independently; costume still from scene.\\n\\n"
                "Allowed changes (pose, expression, costume from scene):\\n"
                "- Pose and body position\\n"
                "- Facial expression and emotion\\n"
                "- Clothing, outfit, and costume – always from the scene description, never from the reference image\\n"
                "- Lighting and atmosphere (consistent with scene anchor)\\n\\n"
                "[REALISM - MANDATORY] Output must look like a real photograph: natural skin texture and pores, real materials and fabrics, natural lighting and shadows, real-world depth and bokeh. No cartoon, no illustration, no CGI or game-like look. Live-action film still quality.\\n\\n"
                f"SCENE DESCRIPTION: {user_prompt}\\n\\n"
                f"Generate a highly realistic, live-action photographic image (16:9 Aspect Ratio) showing the {people_text.upper()} from the reference images in the new scene described above. "
                f"Match the reference for FACE, SKIN, AGE, and HAIR only. Dress and costume must come from the scene description above, not from the reference image."
            )
        else:
            system_instructions = (
                "[REALISM - MANDATORY] Output must look like a real photograph: natural skin texture, real materials, natural lighting. No cartoon, illustration, or CGI look. Live-action film still.\\n\\n"
                f"Generate a highly realistic, live-action photographic image (16:9 Aspect Ratio): {user_prompt}"
            )
        return system_instructions

    def generate_image(self, prompt: str, reference_image_paths: list = None, reference_image_path: str = None, project_id: Optional[str] = None) -> str:
        """
        Generate an image using Gemini 3 Pro via GenAI SDK.
        Saves image to disk under generated_images/<project_id>/ and returns the URL path.
        """
        # Handle both single path (old API) and multiple paths (new API)
        if reference_image_path and not reference_image_paths:
            reference_image_paths = [reference_image_path]
        elif not reference_image_paths:
            reference_image_paths = []

        logger.info("[GENERATE IMAGE] Reference paths received: %s", reference_image_paths)
        
        # 1. Build contents array
        contents = []
        has_reference = False
        
        # Add ALL reference images if provided
        for ref_path in reference_image_paths:
            if not ref_path:
                continue
                
            # Normalize path separators
            ref_path = ref_path.replace('\\', '/')
            if not os.path.isabs(ref_path):
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                backend_dir = os.path.dirname(current_file_dir)
                ref_path = os.path.join(backend_dir, ref_path)
            
            if os.path.exists(ref_path):
                ref_image_part = self._load_reference_image(ref_path)
                if ref_image_part:
                    contents.append(ref_image_part)
                    has_reference = True
        
        # Add text prompt AFTER the reference images
        num_refs = len([c for c in contents if hasattr(c, 'inline_data')])
        wrapped_prompt = self._wrap_prompt(prompt, has_reference, num_references=num_refs)
        
        # Force 16:9 and strong realism on every generation
        wrapped_prompt += (
            "\n\n[TECHNICAL SPECS]\n"
            "Aspect Ratio: 16:9\n"
            "Framing: Cinematic Widescreen\n"
            "Resolution: High Fidelity, 8K quality\n"
            "Style: Live-action photograph, photorealistic, real skin and materials, natural lighting and shadows, no cartoon or illustration or CGI. Must look like a real film still or documentary frame."
        )

        logger.debug("[GENERATE IMAGE] Prompt being sent:\n%s", wrapped_prompt)
        contents.append(wrapped_prompt)
        
        try:
            # 2. Call Gemini 3 Pro Image
            # Note: aspect_ratio param might be supported in future SDK versions or via specific config
            # For now we enforce via strong prompting and model capability
            config = types.GenerateContentConfig(
                safety_settings=[
                    types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                    types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                    types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                    types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE")
                ]
            )
            
            # Attempt to set aspect ratio if supported by the library type hints/runtime
            # if hasattr(config, 'aspect_ratio'): config.aspect_ratio = "16:9"
            response = self._call_image_with_fallback(
                lambda c, cnt=contents, cfg=config: c.models.generate_content(
                    model=IMAGE_MODEL, contents=cnt, config=cfg
                )
            )

            # ... (rest of image extraction logic) ...
            if not response.candidates:
                logger.error("[GENERATE IMAGE] No candidates returned. Response: %s", response)
                try:
                    if hasattr(response, 'prompt_feedback'):
                        logger.error("[GENERATE IMAGE] Prompt Feedback: %s", response.prompt_feedback)
                    if hasattr(response, 'usage_metadata'):
                        logger.error("[GENERATE IMAGE] Usage: %s", response.usage_metadata)
                except Exception as detail_exc:
                    logger.error("[GENERATE IMAGE] Failed to log response details: %s", detail_exc)

                raise RuntimeError(f"No candidates returned. Safety: {getattr(response, 'prompt_feedback', 'Unknown')}")

            content = getattr(response.candidates[0], "content", None)
            parts = list(getattr(content, "parts", None) or [])
            for part in parts:
                if part.inline_data:
                    raw_data = part.inline_data.data
                    mime = part.inline_data.mime_type or "image/jpeg"
                    
                    if isinstance(raw_data, str):
                        image_bytes = base64.b64decode(raw_data)
                    elif isinstance(raw_data, bytes):
                        try:
                            text = raw_data.decode('ascii')
                            if text.startswith('/9j/') or text.startswith('iVBOR'):
                                image_bytes = base64.b64decode(text)
                            else:
                                image_bytes = raw_data
                        except:
                            image_bytes = raw_data
                    else:
                        image_bytes = raw_data
                    
                    ext_map = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}
                    ext = ext_map.get(mime, "jpg")
                    subdir = project_id or "default"
                    from utils.paths import get_user_data_root
                    images_dir = os.path.join(get_user_data_root(), "generated_images", subdir)
                    os.makedirs(images_dir, exist_ok=True)
                    filename = f"{uuid.uuid4()}.{ext}"
                    filepath = os.path.join(images_dir, filename)
                    with open(filepath, 'wb') as f:
                        f.write(image_bytes)
                    logger.info("[GENERATE IMAGE] Saved image to: %s", filepath)
                    return f"/generated_images/{subdir}/{filename}"
            
            raise RuntimeError("No image found in Gemini response.")

        except Exception as e:
            logger.error("[GENERATE IMAGE] Generation failed: %s", e)
            raise RuntimeError(f"Image generation failed: {str(e)}")

    def get_character_visual_brief(self, character_name: str, script_context: str, bible_json: str = "") -> Dict:
        """
        From script context only, extract visual/ethnic brief for the character (no story summary).
        Used to build a passport-style ID photo prompt: language, geography, appearance, nativity/ethnicity.
        """
        prompt = f"""
You are a casting director extracting ONLY visual and identity cues for a character from a script.
Do NOT summarize the story or the character's role. Extract only what is needed for a passport-style ID photo.

CHARACTER NAME: {character_name}

SCRIPT CONTEXT (scenes and mentions):
{script_context[:25000]}

VISUAL BIBLE (if any):
{bible_json[:8000] if bible_json else "None"}

TASK: Output a JSON object with exactly these keys (all strings, be concise):
- script_language: The primary language of the script (e.g. English, Hindi, Spanish).
- geographical_setting: Where the story is set (e.g. India, small-town USA, London).
- appearance_traits: 1-2 sentences describing ONLY physical appearance: age range, build, hair, skin, distinctive features. No actions or story.
- ethnicity_nativity: Ethnicity or regional origin implied for the character (e.g. Indian, American, East Asian, British). Use "Unspecified" only if truly unclear.

Return ONLY valid JSON, no markdown.
"""
        try:
            response = self._call_with_fallback(
                lambda c, p=prompt: c.models.generate_content(model=self.model_name, contents=p)
            )
            out = self._parse_ai_response(response.text)
            return out if isinstance(out, dict) else {}
        except Exception as e:
            logger.warning("[ENTITY IMAGE] Visual brief failed: %s", e)
            return {
                "script_language": "English",
                "geographical_setting": "Unspecified",
                "appearance_traits": "Adult, neutral appearance.",
                "ethnicity_nativity": "Unspecified",
            }

    def generate_entity_image(self, name: str, type: str, description: str, project_id: Optional[str] = None) -> str:
        """
        Generate a visual representation for a character or location.
        For CHARACTERS: ignores description; uses script-derived visual brief and produces passport-style ID photo on white background.
        Uses uploaded character photo as reference if available (project-scoped).
        """
        from services.db_manager import db
        pid = project_id or db.get_default_project_id()

        reference_image = None
        if type.lower() == "character":
            from services.alias_resolver import AliasResolver
            characters_with_photos = db.get_all_characters_with_photos(project_id=pid)
            resolver = AliasResolver()
            canonical = resolver.resolve_name_to_canonical(name, characters_with_photos) or name
            _, canonical_to_db_keys = resolver.build_canonical_identity_mapping(characters_with_photos)
            get_photo_path = lambda n: db.get_character_photo_path(n, project_id=pid)
            reference_image = AliasResolver.get_reference_path_for_canonical(
                canonical, canonical_to_db_keys, get_photo_path
            )
            logger.info("[ENTITY IMAGE] Character: '%s' -> canonical '%s'", name, canonical)
            logger.info("[ENTITY IMAGE] Reference path from DB: %s", reference_image)

        if type.lower() == "character":
            all_scenes = db.get_all_scenes(project_id=pid)
            script_context = "\n".join([
                f"Scene {s.scene_number}: {getattr(s, 'content', '') or getattr(s, 'summary', '')}"
                for s in all_scenes
            ])
            bible = db.get_bible(project_id=pid)
            bible_json = json.dumps(bible, indent=2) if bible else ""
            brief = self.get_character_visual_brief(name, script_context, bible_json)
            appearance = brief.get("appearance_traits", "Adult, neutral appearance.")
            ethnicity = brief.get("ethnicity_nativity", "Unspecified")
            enhanced_prompt = (
                f"Passport-style ID photograph of one person. Character name: {name}. "
                f"Physical description: {appearance}. Ethnicity/nativity: {ethnicity}. "
                f"Plain white background, neutral expression, head and shoulders, professional ID photo style. "
                f"Photorealistic, natural skin and hair, 16:9 crop. No scene, no story, no props—only the person. No cartoon or CGI."
            )
        else:
            enhanced_prompt = f"Live-action photographic reference of {name} ({type}). {description}. Photorealistic, real materials and lighting. No cartoon or CGI."

        url_path = self.generate_image(enhanced_prompt, reference_image_path=reference_image, project_id=pid)
        # Save AI-generated character image as the character's reference so it's used throughout the project
        if type.lower() == "character" and url_path and url_path.startswith("/generated_images/"):
            from utils.paths import get_user_data_root
            parts = url_path.strip("/").split("/")  # e.g. ["generated_images", project_id, "uuid.jpg"]
            if len(parts) >= 3:
                fs_path = os.path.join(get_user_data_root(), "generated_images", parts[1], parts[2])
                if os.path.exists(fs_path):
                    db.store_character_photo(name, fs_path.replace("\\", "/"), project_id=pid)
                    logger.info("[ENTITY IMAGE] Saved AI-generated photo as reference for character: %s", name)
        return url_path

    def generate_entity_analysis(self, entity_name: str, entity_type: str, context_text: str = "") -> Dict:
        """
        Analyze an entity (Character, Location, Prop) to generate a summary and metrics.
        Returns a structure that fits the existing UI: summary + 2 key metrics.
        """
        # Limit context if too large
        context_snippet = context_text[:30000] if context_text else "No specific context provided."
        
        prompt = f"""
        Analyze the following {entity_type} named "{entity_name}" based on the script context provided.

        CONTEXT:
        {context_snippet}

        TASK:
        Generate a JSON analysis specific to the entity type.
        You MUST provide exactly 2 key metrics that fit the following generic structure:
        - summary: A concise narrative description (max 2 sentences).
        - metric_1_label: Label for the first metric (e.g., "Mentions", "Scene Count", "Usage").
        - metric_1_value: Value for the first metric (e.g., "15", "High").
        - metric_2_label: Label for the second metric (e.g., "Sentiment", "Atmosphere", "Type").
        - metric_2_value: Value for the second metric (e.g., "Positive", "Dark", "Symbolic").

        GUIDANCE BY TYPE:
        - CHARACTER: Metric 1 = Mentions (est. count), Metric 2 = Sentiment (One word: Positive/Negative/Neutral/Complex)
        - LOCATION: Metric 1 = Scene Count (est. count), Metric 2 = Atmosphere (One word adjective)
        - PROP: Metric 1 = Usage Freq (High/Med/Low), Metric 2 = Type (Functional/Symbolic)

        OUTPUT JSON FORMAT:
        {{
            "summary": "...",
            "metrics": {{
                "metric_1_label": "...",
                "metric_1_value": "...",
                "metric_2_label": "...",
                "metric_2_value": "..."
            }}
        }}
        
        Return ONLY valid JSON.
        """

        try:
            response = self._call_with_fallback(
                lambda c, p=prompt: c.models.generate_content(model=self.model_name, contents=p)
            )
            return self._parse_ai_response(response.text)
        except Exception as e:
            logger.error("[generate_entity_analysis] Failed for '%s': %s", entity_name, e)
            return {
                "summary": "Analysis unavailable.",
                "metrics": {
                    "metric_1_label": "Metric 1",
                    "metric_1_value": "N/A",
                    "metric_2_label": "Metric 2",
                    "metric_2_value": "N/A"
                }
            }

    # =====================================================================
    # Scene-Chained Continuity Engine Methods
    # =====================================================================

    def generate_scene_anchor(self, scene_context: Dict, bible: Dict = None):
        """
        Generate a SceneAnchor object for visual consistency across shots.
        Called once per scene before any image generation.
        """
        from services.scene_chain import SceneAnchor

        prompt = f"""
        You are a Production Designer creating a visual consistency anchor for a film scene.
        
        Analyze the scene below and produce a detailed visual anchor that will ensure
        every shot in this scene maintains perfect visual consistency.
        
        SCENE CONTEXT:
        Heading: {scene_context.get('heading')}
        Characters: {', '.join(scene_context.get('characters', []))}
        Props: {', '.join(scene_context.get('props', []))}
        Environment: {', '.join(scene_context.get('environment', []))}
        Content: "{scene_context.get('scene_content', '')}"
        
        SCRIPT BIBLE (Global Reference):
        {json.dumps(bible, indent=2) if bible else "Not available"}
        
        OUTPUT FORMAT — Return ONLY valid JSON:
        {{
            "environment_description": "Detailed environment visual description",
            "lighting_conditions": "Specific lighting setup (direction, intensity, source)",
            "time_of_day": "Exact time feel (e.g., 'late afternoon golden hour')",
            "mood": "Emotional atmosphere (e.g., 'tense, claustrophobic')",
            "camera_style": "Overall cinematographic style (e.g., 'handheld documentary, Anamorphic lenses')",
            "color_palette": "Dominant colors and grading (e.g., 'desaturated blues and cold greys')",
            "weather": "Weather/atmospheric conditions",
            "cinematic_style": "Film reference style (e.g., 'Fincher-esque, clinical precision')",
            "character_visual_locks": {{
                "CHARACTER_NAME": "Exact appearance: age, hair, clothing, accessories, skin tone"
            }},
            "prop_visual_locks": {{
                "PROP_NAME": "Exact visual description of prop"
            }},
            "location_visual_locks": {{
                "LOCATION_ELEMENT": "Exact placement and appearance"
            }}
        }}
        """

        anchor_contents = prompt + "\n\nReturn ONLY valid JSON."
        try:
            response = self._call_with_fallback(
                lambda c, cnt=anchor_contents: c.models.generate_content(model=self.model_name, contents=cnt)
            )
            text = response.text.strip()
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                text = match.group(0)
            data = json.loads(text)

            return SceneAnchor(
                environment_description=data.get("environment_description", ""),
                lighting_conditions=data.get("lighting_conditions", ""),
                time_of_day=data.get("time_of_day", ""),
                mood=data.get("mood", ""),
                camera_style=data.get("camera_style", ""),
                color_palette=data.get("color_palette", ""),
                weather=data.get("weather", ""),
                cinematic_style=data.get("cinematic_style", ""),
                character_visual_locks=data.get("character_visual_locks", {}),
                prop_visual_locks=data.get("prop_visual_locks", {}),
                location_visual_locks=data.get("location_visual_locks", {}),
            )
        except Exception as e:
            logger.error("[SCENE_ANCHOR] Error generating anchor: %s", e)
            return SceneAnchor()

    def generate_chained_image(
        self,
        prompt: str,
        reference_image_paths: list = None,
        scene_anchor=None,
        previous_visual_state=None,
        previous_prompt: str = None,
        previous_shot_image_path: str = None,
        anchor_image_path: str = None,
        project_id: Optional[str] = None,
    ) -> str:
        """
        Generate an image with scene-chain continuity conditioning.
        Extends generate_image() by injecting anchor context, previous shot conditioning,
        and continuity instructions.
        
        Returns: URL path to the generated image (e.g. "/generated_images/xxx.jpg")
        """
        from services.db_manager import db
        pid = project_id or db.get_default_project_id()

        if not reference_image_paths:
            reference_image_paths = []

        # 1. Build contents array — images first
        contents = []
        has_reference = False

        # Add entity reference images (character photos)
        for ref_path in reference_image_paths:
            if not ref_path:
                continue
            ref_path = ref_path.replace('\\', '/')
            if not os.path.isabs(ref_path):
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                backend_dir = os.path.dirname(current_file_dir)
                ref_path = os.path.join(backend_dir, ref_path)
            if os.path.exists(ref_path):
                part = self._load_reference_image(ref_path)
                if part:
                    contents.append(part)
                    has_reference = True

        # Add anchor image (Shot 1's generated image, used for Shot 3+)
        if anchor_image_path and os.path.exists(anchor_image_path):
            part = self._load_reference_image(anchor_image_path)
            if part:
                contents.append(part)
                has_reference = True
                logger.info("[CHAINED_IMAGE] Anchor image loaded: %s", anchor_image_path)

        # Add previous shot image (conditioning input)
        if previous_shot_image_path and os.path.exists(previous_shot_image_path):
            part = self._load_reference_image(previous_shot_image_path)
            if part:
                contents.append(part)
                has_reference = True
                logger.info("[CHAINED_IMAGE] Previous shot image loaded: %s", previous_shot_image_path)

        # 2. Build enhanced prompt with continuity context
        prompt_parts = []

        # Scene anchor context
        if scene_anchor:
            prompt_parts.append(scene_anchor.to_prompt_block())

        # Previous shot summary
        if previous_prompt:
            prompt_parts.append(f"\n[PREVIOUS SHOT SUMMARY]\n{previous_prompt}")

        # Previous visual state
        if previous_visual_state:
            prompt_parts.append(f"\n{previous_visual_state.to_prompt_block()}")

        # Current shot description
        prompt_parts.append(f"\n[CURRENT SHOT DESCRIPTION]\n{prompt}")

        # Continuity requirements (for Shot 2+)
        if previous_prompt or previous_shot_image_path:
            prompt_parts.append(
                "\n[CONTINUITY REQUIREMENTS - STRICTLY ENFORCE]\n"
                "- Maintain IDENTICAL character identity: FACE, skin tone, age, and hair from the character reference image (facial traits only)\n"
                "- Preserve the exact AGE of the character(s) from the reference and previous shots; the person must look the same age in every shot (e.g. a child must not appear as an adult in later shots)\n"
                "- Maintain lighting direction, intensity, and color temperature\n"
                "- Maintain same cinematic style and camera language\n"
                "- Maintain same color grading and film look\n"
                "- Maintain environment consistency (furniture placement, window positions, props)\n"
                "- The previous shot image(s) show the visual context to continue from; character reference gives face/identity only\n"
                "- Do not allow stylistic or age drift; the scene must look like one continuous sequence with the same person (same face) at the same age\n"
                "- Visual style: real photograph, photorealistic, natural skin and materials, no cartoon or CGI"
            )

        # Costume lock: first shot's clothing must be worn in all shots of this scene unless script demands a change
        # (For Shot 2, previous_shot_image_path is Shot 1; for Shot 3+, anchor_image_path is Shot 1 – both are already in contents)
        if previous_shot_image_path:
            if anchor_image_path:
                prompt_parts.append(
                    "\n[COSTUME LOCK - DRESS FROM SHOT 1]\n"
                    "The reference image labeled as Shot 1 (visual anchor) above establishes the character's outfit for this scene. "
                    "You MUST preserve the exact same clothing, costume, and dress from that Shot 1 image in this shot – same garments, same colors, same style. "
                    "Trace the outfit from Shot 1: treat it as the costume reference for the entire scene. "
                    "Only change the character's clothing if the scene description EXPLICITLY states a change (e.g. 'changes into...', 'now wearing...', 'removes jacket'). "
                    "Otherwise the character must wear the same clothes as in Shot 1."
                )
            else:
                prompt_parts.append(
                    "\n[COSTUME LOCK - DRESS FROM SHOT 1]\n"
                    "The previous shot image above IS Shot 1 of this scene. "
                    "You MUST preserve the exact same clothing, costume, and dress from that Shot 1 image in this shot – same garments, same colors, same style. "
                    "Trace the outfit from Shot 1: treat it as the costume reference for the entire scene. "
                    "Only change the character's clothing if the scene description EXPLICITLY states a change (e.g. 'changes into...', 'now wearing...', 'removes jacket'). "
                    "Otherwise the character must wear the same clothes as in Shot 1."
                )

        # Shot 1 as visual anchor: when anchor image is provided (Shot 3+), reinforce lighting + costume from Shot 1
        if anchor_image_path:
            prompt_parts.append(
                "\n[VISUAL ANCHOR - SHOT 1] One of the reference images above is Shot 1 of this scene. "
                "Use it for: (1) lighting, color grading, and environment; (2) COSTUME – preserve the exact same clothing/dress from that Shot 1 image in this shot unless the script explicitly says the character changes clothes. "
                "For the character: match FACE, age, and identity from the character reference (facial traits only); match OUTFIT from this Shot 1 anchor image. "
                "Do not age the character up or down in later shots. Prevent drift in later shots."
            )

        enhanced_prompt = "\n".join(prompt_parts)

        # 3. Wrap with identity preservation instructions
        num_refs = len([c for c in contents if hasattr(c, 'inline_data')])
        tech_specs = (
            "\n\n[TECHNICAL SPECS]\n"
            "Aspect Ratio: 16:9\n"
            "Framing: Cinematic Widescreen\n"
            "Resolution: High Fidelity, 8K quality\n"
            "Style: Live-action photograph, photorealistic, real skin and materials, natural lighting and shadows, no cartoon or illustration or CGI. Must look like a real film still or documentary frame."
        )
        wrapped_prompt = self._wrap_prompt(enhanced_prompt, has_reference, num_references=num_refs) + tech_specs
        contents.append(wrapped_prompt)

        logger.info("[CHAINED_IMAGE] Contents: %d items (%d images)", len(contents), num_refs)

        # 4. Call Gemini & extract image; on no-image (e.g. IMAGE_SAFETY), retry with softened prompt + safety line
        from google.genai import types as genai_types
        chained_config = genai_types.GenerateContentConfig(
            safety_settings=[
                genai_types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                genai_types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                genai_types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                genai_types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
            ]
        )
        safety_append = "\n\n[SAFETY] Generate a safe, family-friendly, non-violent visual suitable for all audiences. Avoid graphic, intense, or disturbing content; keep the scene interpretable and mild."

        for attempt in range(2):
            try:
                if attempt == 0:
                    cnt = contents
                else:
                    # Retry with current-shot description softened (harsh words → gentler synonyms) + safety append
                    softened = soften_prompt_for_safety(prompt)
                    prompt_parts_retry = []
                    for p in prompt_parts:
                        if "[CURRENT SHOT DESCRIPTION]" in p and prompt in p:
                            prompt_parts_retry.append(f"\n[CURRENT SHOT DESCRIPTION]\n{softened}")
                        else:
                            prompt_parts_retry.append(p)
                    enhanced_retry = "\n".join(prompt_parts_retry)
                    wrapped_retry = self._wrap_prompt(enhanced_retry, has_reference, num_references=num_refs) + tech_specs + safety_append
                    cnt = contents[:-1] + [wrapped_retry]
                    logger.warning("[CHAINED_IMAGE] Retrying with softened prompt + safety line after no image in response.")
                response = self._call_image_with_fallback(
                    lambda c, cnt=cnt, cfg=chained_config: c.models.generate_content(
                        model=IMAGE_MODEL, contents=cnt, config=cfg
                    )
                )

                if not response.candidates:
                    raise RuntimeError("No candidates returned from Gemini API.")

                cand = response.candidates[0]
                content = getattr(cand, "content", None)
                parts = list(getattr(content, "parts", None) or [])
                for part in parts:
                    if part.inline_data:
                        raw_data = part.inline_data.data
                        mime = part.inline_data.mime_type or "image/jpeg"

                        if isinstance(raw_data, str):
                            image_bytes = base64.b64decode(raw_data)
                        elif isinstance(raw_data, bytes):
                            try:
                                text = raw_data.decode('ascii')
                                if text.startswith('/9j/') or text.startswith('iVBOR') or text.startswith('UklGR'):
                                    image_bytes = base64.b64decode(text)
                                else:
                                    image_bytes = raw_data
                            except (UnicodeDecodeError, Exception):
                                image_bytes = raw_data
                        else:
                            image_bytes = raw_data

                        ext_map = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}
                        ext = ext_map.get(mime, "jpg")
                        subdir = pid or "default"
                        from utils.paths import get_user_data_root
                        images_dir = os.path.join(get_user_data_root(), "generated_images", subdir)
                        os.makedirs(images_dir, exist_ok=True)
                        filename = f"{uuid.uuid4()}.{ext}"
                        filepath = os.path.join(images_dir, filename)
                        with open(filepath, 'wb') as f:
                            f.write(image_bytes)
                        logger.info("[CHAINED_IMAGE] Saved: %s (%d bytes)", filepath, len(image_bytes))
                        return f"/generated_images/{subdir}/{filename}"

                # No image in response – often IMAGE_SAFETY block
                finish_reason = getattr(cand, "finish_reason", None) or getattr(cand, "finishReason", None)
                safety_ratings = getattr(cand, "safety_ratings", None) or getattr(cand, "safetyRatings", None)
                err_detail = f"finish_reason={finish_reason}" + (f", safety_ratings={safety_ratings}" if safety_ratings else "")
                logger.warning("[CHAINED_IMAGE] No image in response (%s). Candidate parts: %d", err_detail, len(parts))
                if attempt == 0:
                    continue
                raise RuntimeError(f"No image in Gemini response (likely safety block: {err_detail}). Try rephrasing the shot or simplifying the scene.")
            except RuntimeError as e:
                if "No image" in str(e) and attempt == 0:
                    logger.warning("[CHAINED_IMAGE] First attempt had no image (likely safety), retrying with softened prompt.")
                    continue
                logger.error("[CHAINED_IMAGE] Generation failed: %s", e)
                raise RuntimeError(f"Chained image generation failed: {str(e)}")
            except Exception as e:
                logger.error("[CHAINED_IMAGE] Generation failed: %s", e)
                raise RuntimeError(f"Chained image generation failed: {str(e)}")
        raise RuntimeError("Chained image generation failed: no image after retry.")

    def recommend_shot_count(self, scene_context: Dict) -> int:
        """
        Director POV: recommend how many shots this scene should have.
        Returns an integer between 1 and 15. Uses Gemini to think from a director's perspective.
        """
        heading = scene_context.get("heading", "")
        content = (scene_context.get("scene_content") or scene_context.get("content", ""))[:4000]
        summary = scene_context.get("summary", "")
        characters = scene_context.get("characters", [])
        location = scene_context.get("location", "")

        prompt = f"""You are an experienced film director and cinematographer.
Given the scene below, decide how many distinct camera setups/shots would best tell this moment.
Consider: coverage (master, mediums, close-ups), pacing, dialogue beats, action, and emotional emphasis.
Reply with ONLY a single integer between 1 and 15. No explanation.

Scene heading: {heading}
Location: {location}
Characters: {', '.join(characters) if isinstance(characters, list) else characters}
Summary: {summary}

Scene content (excerpt):
{content}

How many shots? (integer only):"""

        try:
            response = self._call_with_fallback(
                lambda c, p=prompt: c.models.generate_content(model=self.model_name, contents=p)
            )
            text = (response.text or "").strip()
            # Parse first integer found
            match = re.search(r"\b([1-9]|1[0-5])\b", text)
            if match:
                return int(match.group(1))
            # Fallback if model returns something else
            return min(5, max(1, int(text) if text.isdigit() else 5))
        except Exception as e:
            logger.warning("[recommend_shot_count] Failed: %s", e)
            return 5

    def extract_visual_state(self, prompt_text: str):
        """
        Extract visual state attributes from a shot prompt using text parsing.
        No API call — derived purely from prompt text analysis.
        """
        from services.scene_chain import VisualState

        text_lower = prompt_text.lower()

        # Camera angle detection
        camera_angle = "medium shot"
        for angle in ["extreme close-up", "close-up", "medium close-up", "medium shot",
                       "medium wide", "wide shot", "extreme wide", "low angle",
                       "high angle", "bird's eye", "dutch angle", "over the shoulder"]:
            if angle in text_lower:
                camera_angle = angle
                break

        # Lighting style
        lighting_style = "natural"
        for style in ["harsh", "soft", "diffused", "dramatic", "high key", "low key",
                       "backlit", "rim light", "neon", "candlelight", "moonlight",
                       "fluorescent", "golden hour", "blue hour"]:
            if style in text_lower:
                lighting_style = style
                break

        # Lighting temperature
        lighting_temp = "neutral"
        if any(w in text_lower for w in ["warm", "golden", "amber", "orange"]):
            lighting_temp = "warm"
        elif any(w in text_lower for w in ["cool", "cold", "blue", "cyan"]):
            lighting_temp = "cool"

        # Emotional tone
        emotional_tone = "neutral"
        for tone in ["tense", "peaceful", "melancholic", "joyful", "angry",
                      "romantic", "ominous", "suspenseful", "hopeful", "desperate"]:
            if tone in text_lower:
                emotional_tone = tone
                break

        # Depth of field
        dof = "normal"
        if "shallow" in text_lower or "bokeh" in text_lower:
            dof = "shallow"
        elif "deep focus" in text_lower:
            dof = "deep"

        # Framing
        framing_style = "standard"
        for frame in ["symmetrical", "rule of thirds", "centered", "off-center",
                        "silhouette", "profile", "three-quarter"]:
            if frame in text_lower:
                framing_style = frame
                break

        # Color grading
        color_grading = "natural"
        for grade in ["desaturated", "saturated", "monochrome", "sepia",
                        "teal and orange", "high contrast", "muted"]:
            if grade in text_lower:
                color_grading = grade
                break

        return VisualState(
            camera_angle=camera_angle,
            lighting_style=lighting_style,
            lighting_temperature=lighting_temp,
            character_positions="as described in prompt",
            costume_state="as described in prompt",
            emotional_tone=emotional_tone,
            prop_positions="as described in prompt",
            color_grading=color_grading,
            depth_of_field=dof,
            framing_style=framing_style,
        )
