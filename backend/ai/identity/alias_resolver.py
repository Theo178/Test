"""
Alias Resolution System for Character Reference Images.

Resolves short names (e.g. "Cal") to one canonical character identity (e.g. "Cal Hockley")
so that reference images are correctly matched during shot generation.
Supports canonical identity mapping with aliases; resolution occurs before reference lookup.
"""

import re
from typing import List, Dict, Optional, Tuple


# Optional extra aliases for script names not stored in DB (e.g. "Caledon Hockley" -> "Cal Hockley")
EXTRA_CANONICAL_ALIASES: Dict[str, str] = {
    "Caledon Hockley": "Cal Hockley",
    "Caledon": "Cal Hockley",
}


def _normalize_key(s: str) -> str:
    return s.strip().lower()


def _first_word(name: str) -> str:
    parts = name.strip().split()
    return parts[0].lower() if parts else ""


class AliasResolver:
    """
    Builds canonical identity mapping from names that have reference images.
    Aliases (short names, full names, variants) resolve to one canonical name per identity.
    Reference image lookup must use the canonical name (or its identity keys) after resolution.
    """

    def _identity_groups(self, names_with_photos: List[str]) -> List[List[str]]:
        """
        Group names that refer to the same person only when one name is the
        other's first name (e.g. "Cal" and "Cal Hockley"). Do NOT group
        different people who merely share a first name (e.g. "John Smith" and "John Wayne").
        """
        names = [n.strip() for n in names_with_photos if n.strip()]
        if not names:
            return []

        parent: Dict[str, str] = {}

        def find(x: str) -> str:
            key = _normalize_key(x)
            if key not in parent:
                parent[key] = key
            if parent[key] != key:
                parent[key] = find(parent[key])
            return parent[key]

        def union(a: str, b: str):
            fa, fb = find(a), find(b)
            if fa != fb:
                parent[fa] = fb

        for name in names:
            key = _normalize_key(name)
            first = _first_word(name)
            parts = name.split()
            for other in names:
                if other == name:
                    continue
                other_first = _first_word(other)
                other_parts = other.split()
                # Same identity only if one name is a single word and equals the other's first name
                a_is_first_of_b = len(parts) == 1 and key == other_first
                b_is_first_of_a = len(other_parts) == 1 and _normalize_key(other) == first
                if a_is_first_of_b or b_is_first_of_a:
                    union(name, other)

        groups: Dict[str, List[str]] = {}
        for name in names:
            root = find(name)
            if root not in groups:
                groups[root] = []
            groups[root].append(name)

        return list(groups.values())

    def build_canonical_identity_mapping(
        self,
        names_with_photos: List[str],
        extra_aliases: Optional[Dict[str, str]] = None,
    ) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
        """
        Build canonical identity mapping from DB keys that have photos.

        Returns:
          - alias_map: lowercase alias -> canonical name (one per identity)
          - canonical_to_db_keys: canonical name -> list of DB keys (paths stored under these)
        """
        alias_candidates: Dict[str, List[str]] = {}
        canonical_to_db_keys: Dict[str, List[str]] = {}
        groups = self._identity_groups(names_with_photos)

        for group in groups:
            canonical = max(group, key=len)
            canonical_to_db_keys[canonical] = list(group)

            for name in group:
                name_stripped = name.strip()
                if not name_stripped:
                    continue
                aliases = set()
                aliases.add(_normalize_key(name_stripped))
                parts = name_stripped.split()
                if len(parts) >= 2:
                    aliases.add(parts[0].lower())
                    aliases.add(parts[-1].lower())
                if len(parts) >= 3:
                    last_portion = " ".join(parts[1:]).lower()
                    aliases.add(last_portion)

                for alias in aliases:
                    if alias not in alias_candidates:
                        alias_candidates[alias] = []
                    if canonical not in alias_candidates[alias]:
                        alias_candidates[alias].append(canonical)

        alias_map: Dict[str, str] = {}
        for alias, owners in alias_candidates.items():
            if len(owners) == 1:
                alias_map[alias] = owners[0]

        # Apply extra aliases (e.g. "Caledon Hockley" -> "Cal Hockley")
        merged = extra_aliases or {}
        merged.update(EXTRA_CANONICAL_ALIASES)
        for alias_name, canonical in merged.items():
            if not canonical.strip() or canonical not in canonical_to_db_keys:
                continue
            alias_map[_normalize_key(alias_name)] = canonical

        return alias_map, canonical_to_db_keys

    def build_alias_map(self, canonical_names: List[str]) -> Dict[str, str]:
        """
        Legacy: generate alias -> canonical map without identity grouping.
        Used by tests. For production use build_canonical_identity_mapping.
        """
        alias_map, _ = self.build_canonical_identity_mapping(canonical_names, extra_aliases={})
        return alias_map

    def resolve_characters_in_prompt(
        self, prompt: str, canonical_names: List[str], extra_aliases: Optional[Dict[str, str]] = None
    ) -> List[str]:
        """
        Scan a prompt for character aliases and return the list of
        canonical character names found. Uses canonical identity mapping.

        Matching is case-insensitive and word-boundary safe.
        Longer aliases are checked first. Returns deduplicated canonicals.
        """
        if not prompt or not canonical_names:
            return []

        alias_map, _ = self.build_canonical_identity_mapping(canonical_names, extra_aliases=extra_aliases)
        sorted_aliases = sorted(alias_map.keys(), key=len, reverse=True)

        matched_canonical: List[str] = []
        seen: set = set()

        for alias in sorted_aliases:
            pattern = r"\b" + re.escape(alias) + r"\b"
            if re.search(pattern, prompt, re.IGNORECASE):
                canonical = alias_map[alias]
                if canonical not in seen:
                    matched_canonical.append(canonical)
                    seen.add(canonical)

        return matched_canonical

    def resolve_name_to_canonical(
        self, name: str, names_with_photos: List[str], extra_aliases: Optional[Dict[str, str]] = None
    ) -> Optional[str]:
        """
        Resolve a single name (e.g. scene character or script name) to canonical.
        Returns None if no match. Use before reference image lookup.
        """
        if not name or not names_with_photos:
            return None
        alias_map, _ = self.build_canonical_identity_mapping(names_with_photos, extra_aliases=extra_aliases)
        return alias_map.get(_normalize_key(name))

    @staticmethod
    def extract_entity_markers(prompt: str) -> Dict[str, List[str]]:
        """
        Extract explicit @entity markers from prompt. Case-insensitive.
        Returns {"character": ["Cal", "Rose"], "location": ["Vanity Room"], "prop": ["Mirror"]}.
        Markers take priority over natural-language resolution when present.
        """
        import re
        result: Dict[str, List[str]] = {"character": [], "location": [], "prop": []}
        if not prompt:
            return result
        # Match @character:Name, @location:Name, @prop:Name (name: no @ , . or newline)
        for kind in ("character", "location", "prop"):
            pattern = r"@" + kind + r"\s*:\s*([^@\n,.]+)"
            for m in re.finditer(pattern, prompt, re.IGNORECASE):
                name = m.group(1).strip()
                if name and name not in result[kind]:
                    result[kind].append(name)
        return result

    @staticmethod
    def get_reference_path_for_canonical(
        canonical: str,
        canonical_to_db_keys: Dict[str, List[str]],
        get_path_fn,
    ) -> Optional[str]:
        """
        Get reference image path for a canonical identity.
        Tries canonical first, then each DB key in the identity. Fallback-safe.
        """
        keys_to_try = canonical_to_db_keys.get(canonical, [canonical])
        for key in keys_to_try:
            path = get_path_fn(key)
            if path:
                return path
        return get_path_fn(canonical)
