import json
import os
import tempfile
import threading
import uuid
from dataclasses import asdict
from typing import Dict, List, Optional

from utils.paths import get_user_data_root

# Projects and DB are stored per OS user (local to you, not global)
DB_FILE = os.path.join(get_user_data_root(), "script_db.json")

# Module-level lock: serialises all concurrent DB writes across threads
_db_lock = threading.Lock()


def _empty_project() -> Dict:
    """Return a new empty project data dict."""
    return {
        "created_at": "",
        "name": "",
        "scenes": [],
        "bible": {},
        "character_photos": {},
        "entity_registry": {"characters": {}, "locations": {}, "props": {}},
        "reference_images": {},
        "entity_analysis": {},
    }


class DBManager:
    _instance = None
    _singleton_lock = threading.Lock()

    def __new__(cls):
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = super(DBManager, cls).__new__(cls)
                cls._instance._write_lock = threading.Lock()
                cls._instance._load_db()
        return cls._instance

    def _load_db(self):
        """Load database from JSON file and migrate to project structure if needed."""
        if os.path.exists(DB_FILE):
            try:
                with open(DB_FILE, "r") as f:
                    self.data = json.load(f)
            except Exception:
                self.data = {}
        else:
            self.data = {}

        # Ensure projects structure exists
        if "projects" not in self.data:
            self.data["projects"] = {}
        if "default_project_id" not in self.data:
            self.data["default_project_id"] = None
        self.data.setdefault("version", 1)

        # Migrate legacy single-project data into a default project
        self._legacy_migration()

    def _legacy_migration(self):
        """
        Consolidates all one-time legacy migrations. Called once at startup from _load_db().

        Handles:
        1. _migrate_to_projects  – moves pre-project top-level scenes/bible/character_photos
           into the project structure (v0 → v1 format).
        2. _migrate_project_entity_registry – builds entity_registry for every project that
           has scenes or character_photos but no populated entity_registry (v1 gap-fill).
        """
        self._migrate_to_projects()
        for proj in self.data.get("projects", {}).values():
            self._migrate_project_entity_registry(proj)

    def _migrate_to_projects(self):
        """If DB has top-level scenes/bible/character_photos, move them into a default project."""
        # Legacy format: data has "scenes" at top level (and possibly "bible", "character_photos")
        if "scenes" in self.data:
            project_id = str(uuid.uuid4())
            self.data["projects"][project_id] = {
                "created_at": "",  # Unknown for migrated
                "name": "Default (migrated)",
                "scenes": self.data["scenes"],
                "bible": self.data.get("bible", {}),
                "character_photos": self.data.get("character_photos", {}),
            }
            self.data["default_project_id"] = project_id
            # Remove legacy keys (keep "projects" and "default_project_id")
            for key in ["scenes", "bible", "character_photos"]:
                self.data.pop(key, None)
            self._save_db()
        # Do not auto-create a default project; hub shows "No projects yet" and user creates explicitly.

    def _save_db(self):
        """Atomically save database to JSON file (write-then-replace) under a thread lock."""
        with _db_lock:
            try:
                db_dir = os.path.dirname(DB_FILE) or "."
                with tempfile.NamedTemporaryFile(
                    "w", dir=db_dir, delete=False, suffix=".tmp"
                ) as tmp:
                    json.dump(self.data, tmp, indent=2)
                    tmp_path = tmp.name
                os.replace(tmp_path, DB_FILE)
            except Exception as e:
                print(f"Error saving DB: {e}")

    def _migrate_project_entity_registry(self, proj: Dict):
        """If project has scenes but no entity_registry (or empty), build from scenes + character_photos."""
        reg = proj.get("entity_registry") or {}
        chars = reg.get("characters", {})
        if not chars and (proj.get("scenes") or proj.get("character_photos")):
            from utils.aggregator import build_entity_registry_from_scenes
            scenes = proj.get("scenes", [])
            if scenes:
                built = build_entity_registry_from_scenes(scenes)
                proj["entity_registry"] = built
            else:
                proj["entity_registry"] = {"characters": {}, "locations": {}, "props": {}}
            ref_img = proj.get("reference_images") or {}
            photos = proj.get("character_photos", {})
            for name, path in photos.items():
                if not name or not path:
                    continue
                eid = self.resolve_name_to_entity_id(proj, "character", name)
                if not eid:
                    eid = str(uuid.uuid4())
                    proj["entity_registry"].setdefault("characters", {})[eid] = {
                        "canonical_name": name.strip(),
                        "normalized_key": self._normalize_key(name),
                        "aliases": [],
                    }
                ref_img.setdefault(eid, [])
                if path not in ref_img[eid]:
                    ref_img[eid].append(path)
            proj["reference_images"] = ref_img
            self._save_db()

    def _resolve_project_id(self, project_id: Optional[str]) -> Optional[str]:
        """Return project_id to use; if None, use default. Returns None only if no projects exist."""
        pid = project_id or self.data.get("default_project_id")
        if pid and pid in self.data.get("projects", {}):
            return pid
        # Fallback: first project
        projects = self.data.get("projects", {})
        if projects:
            return next(iter(projects))
        return None

    def _project_data(self, project_id: Optional[str]) -> Dict:
        """Get the data dict for a project; ensures structure exists."""
        pid = self._resolve_project_id(project_id)
        if pid is None:
            raise RuntimeError(
                "No projects exist. Create a project first before performing this operation."
            )
        projects = self.data.setdefault("projects", {})
        if pid not in projects:
            projects[pid] = _empty_project()
        proj = projects[pid]
        for key in ("scenes", "bible", "character_photos"):
            if key not in proj:
                proj[key] = [] if key == "scenes" else {}
        if "entity_registry" not in proj:
            proj["entity_registry"] = {"characters": {}, "locations": {}, "props": {}}
        if "reference_images" not in proj:
            proj["reference_images"] = {}
        if "entity_analysis" not in proj:
            proj["entity_analysis"] = {}
        return proj

    def create_project(self, name: str = "") -> str:
        """Create a new project and set it as default. Returns project_id."""
        project_id = str(uuid.uuid4())
        from datetime import datetime
        self.data.setdefault("projects", {})[project_id] = {
            "created_at": datetime.utcnow().isoformat() + "Z",
            "name": name or "Untitled",
            "scenes": [],
            "bible": {},
            "character_photos": {},
            "entity_registry": {"characters": {}, "locations": {}, "props": {}},
            "reference_images": {},
            "entity_analysis": {},
        }
        self.data["default_project_id"] = project_id
        self._save_db()
        return project_id

    def list_projects(self) -> List[Dict]:
        """List all projects (id, name, created_at) for UI."""
        result = []
        for pid, proj in self.data.get("projects", {}).items():
            result.append({
                "id": pid,
                "name": proj.get("name", "Untitled"),
                "created_at": proj.get("created_at", ""),
            })
        return result

    def get_default_project_id(self) -> Optional[str]:
        """Return current default project id."""
        return self.data.get("default_project_id")

    def set_default_project(self, project_id: str) -> bool:
        """Set default project. Returns True if project exists."""
        if project_id in self.data.get("projects", {}):
            self.data["default_project_id"] = project_id
            self._save_db()
            return True
        return False

    def rename_project(self, project_id: str, name: str) -> bool:
        """Rename a project. Returns True if project exists."""
        proj = self.data.get("projects", {}).get(project_id)
        if not proj:
            return False
        proj["name"] = (name or "Untitled").strip()
        self._save_db()
        return True

    def delete_project(self, project_id: str) -> bool:
        """Remove a project and its data. If it was default, set default to another project. Returns True if deleted."""
        projects = self.data.get("projects", {})
        if project_id not in projects:
            return False
        del projects[project_id]
        if self.data.get("default_project_id") == project_id:
            self.data["default_project_id"] = next(iter(projects), None)
        self._save_db()
        return True

    def store_scenes(self, scenes: List[any], project_id: Optional[str] = None):
        """Store scenes for a project (replaces existing)."""
        proj = self._project_data(project_id)
        serialized = []
        for scene in scenes:
            if hasattr(scene, "__dict__") and not isinstance(scene, dict):
                serialized.append(asdict(scene) if hasattr(scene, "__dataclass_fields__") else scene.__dict__)
            elif isinstance(scene, dict):
                serialized.append(scene)
            else:
                serialized.append(scene.__dict__)
        proj["scenes"] = serialized
        self._save_db()

    def get_scene(self, scene_number: int, project_id: Optional[str] = None):
        """Retrieve a scene by number within a project."""
        from types import SimpleNamespace
        proj = self._project_data(project_id)
        for scene in proj.get("scenes", []):
            if scene.get("scene_number") == scene_number:
                return SimpleNamespace(**scene)
        return None

    def get_all_scenes(self, project_id: Optional[str] = None) -> List[any]:
        """Retrieve all scenes for a project."""
        from types import SimpleNamespace
        proj = self._project_data(project_id)
        return [SimpleNamespace(**s) for s in proj.get("scenes", [])]

    def store_bible(self, bible: Dict, project_id: Optional[str] = None):
        """Store the Visual Bible for a project."""
        proj = self._project_data(project_id)
        proj["bible"] = bible
        self._save_db()

    def get_bible(self, project_id: Optional[str] = None) -> Dict:
        """Retrieve the Visual Bible for a project."""
        proj = self._project_data(project_id)
        return proj.get("bible", {})

    def store_character_photo(self, character_name: str, file_path: str, project_id: Optional[str] = None):
        """Store character photo path for a project. Links to entity_id; keeps character_photos for backward compat."""
        proj = self._project_data(project_id)
        proj.setdefault("character_photos", {})[character_name] = file_path
        eid = self.resolve_name_to_entity_id(proj, "character", character_name)
        if not eid:
            eid = str(uuid.uuid4())
            proj.setdefault("entity_registry", {}).setdefault("characters", {})[eid] = {
                "canonical_name": character_name.strip(),
                "normalized_key": self._normalize_key(character_name),
                "aliases": [],
            }
        proj.setdefault("reference_images", {}).setdefault(eid, [])
        if file_path not in proj["reference_images"][eid]:
            proj["reference_images"][eid].append(file_path)
        self._save_db()

    def get_character_photo_path(self, character_name: str, project_id: Optional[str] = None) -> Optional[str]:
        """Retrieve character photo path for a project. Prefers entity_id-linked reference_images. Case-insensitive fallback for character_photos."""
        proj = self._project_data(project_id)
        eid = self.resolve_name_to_entity_id(proj, "character", character_name)
        if eid:
            paths = proj.get("reference_images", {}).get(eid, [])
            if paths:
                return paths[0]
        photos = proj.get("character_photos", {})
        path = photos.get(character_name)
        if path:
            return path
        # Case-insensitive fallback so "VISHWAS" upload matches "Vishwas" when opening
        key_lower = (character_name or "").strip().lower()
        for name, p in photos.items():
            if (name or "").strip().lower() == key_lower:
                return p
        return None

    def delete_character_photo(self, character_name: str, project_id: Optional[str] = None) -> bool:
        """Delete character photo from a project (both character_photos and reference_images)."""
        proj = self._project_data(project_id)
        photos = proj.get("character_photos", {})
        path = photos.get(character_name)
        removed = False
        if character_name in photos:
            del photos[character_name]
            removed = True
        eid = self.resolve_name_to_entity_id(proj, "character", character_name)
        if eid and path:
            ref_list = proj.get("reference_images", {}).get(eid, [])
            if path in ref_list:
                ref_list.remove(path)
                if not ref_list:
                    proj.get("reference_images", {}).pop(eid, None)
                removed = True
        if removed:
            self._save_db()
        return removed

    def get_all_characters_with_photos(self, project_id: Optional[str] = None) -> List[str]:
        """Get list of canonical character names that have reference images (entity_id-based + legacy)."""
        proj = self._project_data(project_id)
        names = set()
        reg = proj.get("entity_registry", {}).get("characters", {})
        for eid, paths in (proj.get("reference_images", {}) or {}).items():
            if paths and eid in reg:
                names.add(reg[eid].get("canonical_name", ""))
        for name in proj.get("character_photos", {}).keys():
            if name and name.strip():
                names.add(name.strip())
        return sorted(names, key=lambda x: x.lower())

    def get_reference_path_resolved(self, name: str, project_id: Optional[str] = None) -> Optional[str]:
        """Get reference image path (exact or case-insensitive) for a project."""
        if not name or not name.strip():
            return None
        proj = self._project_data(project_id)
        photos = proj.get("character_photos", {})
        path = photos.get(name)
        if path:
            return path
        key_lower = name.strip().lower()
        for key, value in photos.items():
            if key.strip().lower() == key_lower:
                return value
        return None

    @staticmethod
    def _normalize_key(s: str) -> str:
        return (s or "").strip().lower()

    def resolve_name_to_entity_id(self, proj: Dict, entity_type: str, name: str) -> Optional[str]:
        """Resolve a name to entity_id within a project's entity_registry. proj is raw project dict."""
        if not name or not name.strip():
            return None
        reg = proj.get("entity_registry") or {}
        by_type = reg.get(entity_type, {})
        nk = self._normalize_key(name)
        for eid, rec in by_type.items():
            if self._normalize_key(rec.get("canonical_name", "")) == nk:
                return eid
            if nk in [self._normalize_key(a) for a in rec.get("aliases", [])]:
                return eid
        return None

    def get_entity_registry(self, project_id: Optional[str] = None) -> Dict:
        """Return entity_registry for project (characters, locations, props)."""
        proj = self._project_data(project_id)
        return proj.get("entity_registry", {"characters": {}, "locations": {}, "props": {}})

    def store_entity_registry(self, registry: Dict, project_id: Optional[str] = None):
        """Store entity registry for a project."""
        proj = self._project_data(project_id)
        proj["entity_registry"] = registry
        self._save_db()

    def get_entity_by_name(self, project_id: Optional[str], entity_type: str, name: str) -> Optional[Dict]:
        """Resolve name to entity record { entity_id, canonical_name, ... } or None."""
        proj = self._project_data(project_id)
        eid = self.resolve_name_to_entity_id(proj, entity_type, name)
        if not eid:
            return None
        reg = proj.get("entity_registry", {}).get(entity_type, {})
        rec = reg.get(eid)
        if not rec:
            return None
        return {"entity_id": eid, **rec}

    def get_reference_images_for_entity(self, project_id: Optional[str], entity_id: str) -> List[str]:
        """Return list of reference image paths for an entity (from reference_images or legacy character_photos)."""
        proj = self._project_data(project_id)
        paths = list(proj.get("reference_images", {}).get(entity_id, []))
        if paths:
            return paths
        return []

    def _entity_analysis_key(self, entity_type: str, entity_name: str) -> str:
        """Stable cache key for entity analysis (case-insensitive)."""
        return f"{entity_type}:{self._normalize_key(entity_name)}"

    def get_entity_analysis(self, project_id: Optional[str], entity_type: str, entity_name: str) -> Optional[Dict]:
        """Return cached entity analysis if stored for this project."""
        proj = self._project_data(project_id)
        cache = proj.get("entity_analysis", {})
        key = self._entity_analysis_key(entity_type, entity_name)
        return cache.get(key)

    def store_entity_analysis(self, project_id: Optional[str], entity_type: str, entity_name: str, analysis: Dict):
        """Store entity analysis for this project (persists across sessions)."""
        proj = self._project_data(project_id)
        proj.setdefault("entity_analysis", {})[self._entity_analysis_key(entity_type, entity_name)] = analysis
        self._save_db()


# Global instance
db = DBManager()
