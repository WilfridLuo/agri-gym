"""
AGMMU Knowledge Base Loader

Load and normalize AGMMU into queryable facts for tool-calling agents.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
from PIL import Image


CANONICAL_FIELD_ALIASES = {
    "species": "species",
    "management instructions": "management_instructions",
    "management_instructions": "management_instructions",
    "symptom description": "symptom_description",
    "symptom_description": "symptom_description",
    "image description": "image_description",
    "image_description": "image_description",
    "insect/pest": "insect_or_pest",
    "insect_or_pest": "insect_or_pest",
    "disease/issue identification": "disease_or_issue_identification",
    "disease_or_issue_identification": "disease_or_issue_identification",
}


FIELD_GROUPS = {
    "species": "identity",
    "image_description": "visual",
    "symptom_description": "symptom",
    "disease_or_issue_identification": "diagnosis",
    "insect_or_pest": "pest",
    "management_instructions": "management",
}


QUERY_TERM_EXPANSION = {
    "evergreen": ["conifer", "spruce", "pine", "cedar", "juniper", "arborvitae"],
    "cedar": ["evergreen", "conifer", "juniper", "arborvitae"],
    "bark": ["trunk", "stem"],
    "scraped": ["strip", "stripped", "rubbing", "damage"],
    "white": ["powdery", "lichen", "mold", "fungal"],
    "disease": ["pathogen", "fungus", "infection", "blight"],
    "fungus": ["fungal", "pathogen", "disease"],
    "pest": ["insect", "mite", "bug"],
}


STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "and", "or", "in", "on", "for", "with",
    "this", "that", "it", "be", "as", "by", "from", "at", "any", "there", "way", "get", "rid", "our",
    "my", "your", "what", "why", "how", "can", "could", "would", "should", "have", "has", "had", "been",
}


@dataclass
class AGMMUFact:
    """A normalized QA fact from AGMMU."""

    faq_id: str
    species: str
    field: str
    question: str
    answer: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "faq_id": self.faq_id,
            "species": self.species,
            "field": self.field,
            "question": self.question,
            "answer": self.answer,
        }


@dataclass
class AGMMUItem:
    """Normalized AGMMU entry."""

    faq_id: str
    species: str
    content: Dict[str, Any]
    facts: List[AGMMUFact] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "faq_id": self.faq_id,
            "species": self.species,
            "content": self.content,
            "facts": [f.to_dict() for f in self.facts],
        }


class AGMMULoader:
    """AGMMU KB loader with canonical fact normalization and search APIs."""

    def __init__(self):
        self.items: List[AGMMUItem] = []
        self.index: Dict[str, AGMMUItem] = {}
        self.species_index: Dict[str, List[AGMMUItem]] = {}
        self.facts: List[AGMMUFact] = []
        self.kb_root: Optional[Path] = None
        self.visual_index: List[Dict[str, Any]] = []

    @staticmethod
    def _normalize_field_name(field_name: str) -> str:
        raw = str(field_name or "").strip().lower()
        canonical = CANONICAL_FIELD_ALIASES.get(raw, raw)
        canonical = re.sub(r"[^a-z0-9]+", "_", canonical)
        return canonical.strip("_") or "unknown_field"

    @staticmethod
    def _normalize_qa_entry(value: Any) -> Dict[str, str]:
        """Normalize value into {'q':..., 'a':...}."""
        if isinstance(value, dict):
            q = str(value.get("q", "") or "").strip()
            a = str(value.get("a", "") or "").strip()
            return {"q": q, "a": a}
        if value is None:
            return {"q": "", "a": ""}
        text = str(value).strip()
        return {"q": "", "a": text}

    @staticmethod
    def _extract_raw_qa(item_data: Dict[str, Any]) -> Dict[str, Any]:
        """Accept current AGMMU and likely wrapper variants without assuming fixed keys."""
        for key in ("finetuning qa", "finetuning_qa", "finetuning QA", "qa"):
            value = item_data.get(key)
            if isinstance(value, dict):
                return value
        return {}

    def _normalize_item(self, item_data: Dict[str, Any]) -> Optional[AGMMUItem]:
        faq_id = str(item_data.get("faq-id") or item_data.get("faq_id") or item_data.get("id") or "").strip()
        if not faq_id:
            return None

        raw_qa = self._extract_raw_qa(item_data)
        normalized_qa: Dict[str, Dict[str, str]] = {}
        raw_field_map: Dict[str, str] = {}

        for raw_key, raw_value in raw_qa.items():
            canonical_key = self._normalize_field_name(raw_key)
            normalized_qa[canonical_key] = self._normalize_qa_entry(raw_value)
            raw_field_map[canonical_key] = str(raw_key)

        # species is mandatory for indexing; fallback to top-level if needed.
        species = normalized_qa.get("species", {}).get("a", "").strip()
        if not species:
            species = str(item_data.get("species", "")).strip()
        if not species:
            return None

        facts: List[AGMMUFact] = []
        for field_name, qa in normalized_qa.items():
            if qa.get("q") or qa.get("a"):
                facts.append(
                    AGMMUFact(
                        faq_id=faq_id,
                        species=species,
                        field=field_name,
                        question=qa.get("q", ""),
                        answer=qa.get("a", ""),
                    )
                )

        # Backward-compatible flattened content for existing tools.
        content: Dict[str, Any] = {
            "qa": normalized_qa,
            "raw_field_map": raw_field_map,
            "raw": item_data,
            "images": item_data.get("images", []),
            "field_groups": {
                field_name: FIELD_GROUPS.get(field_name, "other")
                for field_name in normalized_qa
            },
        }
        for field_name, qa in normalized_qa.items():
            content[field_name] = qa.get("a", "")
            content[f"{field_name}_question"] = qa.get("q", "")

        return AGMMUItem(
            faq_id=faq_id,
            species=species,
            content=content,
            facts=facts,
        )

    def load_json(self, json_path: str) -> None:
        """Load AGMMU JSON and build indexes."""
        json_file = Path(json_path)
        if not json_file.exists():
            raise FileNotFoundError(f"File not found: {json_path}")

        self.kb_root = json_file.parent

        print(f"Loading AGMMU from {json_path}...")

        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            items_list = list(data.values()) if data else []
        elif isinstance(data, list):
            items_list = data
        else:
            raise ValueError("Unsupported JSON format")

        self.items = []
        self.index = {}
        self.species_index = {}
        self.facts = []
        self.visual_index = []

        for item_data in items_list:
            if not isinstance(item_data, dict):
                continue

            item = self._normalize_item(item_data)
            if item is None:
                continue

            self.items.append(item)
            self.index[item.faq_id] = item
            self.species_index.setdefault(item.species, []).append(item)
            self.facts.extend(item.facts)

        print(f"✓ Loaded {len(self.items)} items")
        print(f"✓ Found {len(self.species_index)} species")
        print(f"✓ Built {len(self.facts)} normalized facts")

    def get_by_id(self, faq_id: str) -> Optional[AGMMUItem]:
        return self.index.get(faq_id)

    def get_by_species(self, species: str) -> List[AGMMUItem]:
        # Exact first
        exact = self.species_index.get(species)
        if exact is not None:
            return exact

        # Case-insensitive fallback
        s = species.lower().strip()
        return [item for item in self.items if item.species.lower() == s]

    @staticmethod
    def _item_search_text(item: AGMMUItem) -> str:
        parts = [item.species]
        for fact in item.facts:
            if fact.field != "species":
                parts.extend([fact.question, fact.answer])
        return " ".join([p for p in parts if p]).lower()

    @staticmethod
    def _tokenize_text(text: str) -> List[str]:
        tokens = re.findall(r"[a-zA-Z0-9_\-/]+", (text or "").lower())
        return [t for t in tokens if t and t not in STOPWORDS and len(t) > 1]

    def _expand_query_terms(self, query: str) -> List[str]:
        base_terms = self._tokenize_text(query)
        expanded = set(base_terms)
        for t in list(base_terms):
            for syn in QUERY_TERM_EXPANSION.get(t, []):
                expanded.add(syn)
        return list(expanded)

    @staticmethod
    def _hybrid_match_score(query: str, query_terms: List[str], text: str) -> int:
        if not text:
            return 0
        text_lower = text.lower()
        score = 0

        full = (query or "").strip().lower()
        if full and full in text_lower:
            score += 8

        for t in query_terms:
            if t in text_lower:
                # token hit + weak term frequency bonus
                score += 2 + min(2, text_lower.count(t))

        return score

    def search_by_keyword(self, keyword: str, limit: int = 10) -> List[AGMMUItem]:
        keyword_lower = keyword.lower().strip()
        if not keyword_lower:
            return []

        query_terms = self._expand_query_terms(keyword)

        scored = []
        for item in self.items:
            text = self._item_search_text(item)
            score = self._hybrid_match_score(keyword, query_terms, text)
            if score > 0:
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in scored[:limit]]

    def search_by_species_and_keyword(self, species: str, keyword: str, limit: int = 10) -> List[AGMMUItem]:
        keyword_lower = keyword.lower().strip()
        if not keyword_lower:
            return []

        query_terms = self._expand_query_terms(keyword)

        species_items = self.get_by_species(species)
        scored = []
        for item in species_items:
            text = self._item_search_text(item)
            score = self._hybrid_match_score(keyword, query_terms, text)
            if score > 0:
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in scored[:limit]]

    def search_facts(
        self,
        keyword: str,
        species: Optional[str] = None,
        field: Optional[str] = None,
        limit: int = 20,
    ) -> List[AGMMUFact]:
        """Search normalized QA facts for tool-friendly retrieval."""
        keyword_lower = keyword.lower().strip()
        if not keyword_lower:
            return []

        query_terms = self._expand_query_terms(keyword)

        canonical_field = self._normalize_field_name(field) if field else None
        results: List[tuple[int, AGMMUFact]] = []

        for fact in self.facts:
            if species and fact.species.lower() != species.lower().strip():
                continue
            if canonical_field and fact.field != canonical_field:
                continue

            text = f"{fact.question} {fact.answer}".lower()
            score = self._hybrid_match_score(keyword, query_terms, text)
            if score > 0:
                results.append((score, fact))

        results.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in results[:limit]]

    def search_facts_scored(
        self,
        keyword: str,
        species: Optional[str] = None,
        field: Optional[str] = None,
        limit: int = 20,
    ) -> List[Tuple[int, AGMMUFact]]:
        """Search facts and keep lightweight lexical scores for reranking/debugging."""
        keyword_lower = keyword.lower().strip()
        if not keyword_lower:
            return []

        query_terms = self._expand_query_terms(keyword)
        canonical_field = self._normalize_field_name(field) if field else None
        out: List[Tuple[int, AGMMUFact]] = []
        for fact in self.facts:
            if species and fact.species.lower() != species.lower().strip():
                continue
            if canonical_field and fact.field != canonical_field:
                continue
            score = self._hybrid_match_score(keyword, query_terms, f"{fact.question} {fact.answer}".lower())
            if score > 0:
                out.append((score, fact))
        out.sort(key=lambda x: x[0], reverse=True)
        return out[:limit]

    def get_facts(
        self,
        faq_id: Optional[str] = None,
        species: Optional[str] = None,
        field: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[AGMMUFact]:
        """Return facts with optional filters."""
        canonical_field = self._normalize_field_name(field) if field else None

        out: List[AGMMUFact] = []
        for fact in self.facts:
            if faq_id and fact.faq_id != faq_id:
                continue
            if species and fact.species.lower() != species.lower().strip():
                continue
            if canonical_field and fact.field != canonical_field:
                continue
            out.append(fact)
            if limit is not None and len(out) >= limit:
                break
        return out

    def get_case_evidence(self, faq_id: str, max_facts: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Return a full case bundle so tools can ground answers in one AGMMU record."""
        item = self.get_by_id(str(faq_id))
        if item is None:
            return None

        facts = item.facts if max_facts is None else item.facts[:max_facts]
        by_group: Dict[str, List[Dict[str, Any]]] = {}
        for fact in facts:
            group = FIELD_GROUPS.get(fact.field, "other")
            by_group.setdefault(group, []).append(fact.to_dict())

        return {
            "faq_id": item.faq_id,
            "species": item.species,
            "images": item.content.get("images", []),
            "facts": [fact.to_dict() for fact in facts],
            "facts_by_group": by_group,
            "issue_type": self.infer_issue_type(item),
        }

    @staticmethod
    def infer_issue_type(item: AGMMUItem) -> str:
        text = " ".join(
            str(x)
            for fact in item.facts
            for x in (fact.field, fact.question, fact.answer)
        ).lower()
        if any(k in text for k in ["deer", "squirrel", "rabbit", "vole", "rodent", "animal", "antler", "rub"]):
            return "wildlife_or_physical_damage"
        if any(k in text for k in ["insect", "pest", "mite", "aphid", "beetle", "borer", "caterpillar", "adelgid"]):
            return "pest"
        if any(k in text for k in ["fung", "blight", "rot", "mold", "mildew", "virus", "bacteria", "pathogen", "disease"]):
            return "disease"
        if any(k in text for k in ["water", "drought", "fertiliz", "nutrient", "herbicide", "weather", "winter"]):
            return "abiotic_or_cultural"
        if "management_instructions" in item.content and len(item.facts) <= 2:
            return "management"
        return "general"

    def stats(self) -> Dict[str, Any]:
        stats = {
            "total_items": len(self.items),
            "total_species": len(self.species_index),
            "species_list": list(self.species_index.keys()),
            "total_facts": len(self.facts),
            "total_visual_entries": len(self.visual_index),
        }

        if self.items:
            fields = sorted({fact.field for fact in self.facts})

            coverage = {}
            for field_name in fields:
                count = sum(
                    1
                    for item in self.items
                    if item.content.get(field_name)
                )
                coverage[field_name] = f"{count / len(self.items) * 100:.2f}%"

            stats["field_coverage"] = coverage
            stats["field_groups"] = FIELD_GROUPS

        return stats

    def get_items(self, species: Optional[str] = None, limit: Optional[int] = None) -> List[AGMMUItem]:
        if species:
            items = self.get_by_species(species)
        else:
            items = self.items

        if limit is not None:
            return items[:limit]
        return items

    def suggest_species(self, species_query: str, limit: int = 5) -> List[str]:
        """Suggest likely species keys when exact match fails."""
        q = (species_query or "").strip().lower()
        if not q:
            return []

        candidates = list(self.species_index.keys())

        # 1) substring match
        sub = [s for s in candidates if q in s.lower() or s.lower() in q]
        if sub:
            return sub[:limit]

        # 2) token overlap fallback
        q_tokens = set(q.replace("/", " ").replace("_", " ").split())
        scored = []
        for s in candidates:
            s_tokens = set(s.lower().replace("/", " ").replace("_", " ").split())
            overlap = len(q_tokens & s_tokens)
            if overlap > 0:
                scored.append((overlap, s))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [x[1] for x in scored[:limit]]

    def load_processed_json(self, processed_json_path: str) -> None:
        """Load normalized KB from an offline processed JSON file."""
        json_file = Path(processed_json_path)
        if not json_file.exists():
            raise FileNotFoundError(f"File not found: {processed_json_path}")

        self.kb_root = json_file.parent

        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Accept manifest JSON directly.
        if isinstance(data, dict) and data.get("processed_kb"):
            manifest_target = Path(str(data["processed_kb"]))
            if not manifest_target.is_absolute():
                manifest_target = json_file.parent / manifest_target
            elif not manifest_target.exists():
                sibling = json_file.parent / manifest_target.name
                if sibling.exists():
                    manifest_target = sibling
            if not manifest_target.exists():
                raise FileNotFoundError(f"Manifest points to missing processed_kb: {manifest_target}")
            with open(manifest_target, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.kb_root = manifest_target.parent

        # Accept common wrappers.
        if isinstance(data, dict):
            if isinstance(data.get("items"), list):
                data = data["items"]
            elif all(isinstance(v, dict) for v in data.values()):
                data = list(data.values())

        if not isinstance(data, list):
            raise ValueError("Processed KB JSON must be a list, or a manifest JSON with processed_kb")

        self.items = []
        self.index = {}
        self.species_index = {}
        self.facts = []
        self.visual_index = []

        for row in data:
            if not isinstance(row, dict):
                continue
            faq_id = str(row.get("faq_id", "")).strip()
            species = str(row.get("species", "")).strip()
            content = row.get("content", {}) or {}
            if not faq_id or not species:
                continue

            item_facts: List[AGMMUFact] = []
            for f in row.get("facts", []) or []:
                if not isinstance(f, dict):
                    continue
                fact = AGMMUFact(
                    faq_id=str(f.get("faq_id", faq_id)),
                    species=str(f.get("species", species)),
                    field=str(f.get("field", "")),
                    question=str(f.get("question", "")),
                    answer=str(f.get("answer", "")),
                )
                item_facts.append(fact)

            item = AGMMUItem(
                faq_id=faq_id,
                species=species,
                content=content,
                facts=item_facts,
            )

            self.items.append(item)
            self.index[item.faq_id] = item
            self.species_index.setdefault(item.species, []).append(item)
            self.facts.extend(item_facts)

    @staticmethod
    def _compute_image_vector(image_path: Path) -> Optional[np.ndarray]:
        """Compute a lightweight color-histogram vector for image retrieval."""
        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                arr = np.array(img)
        except Exception:
            return None

        if arr.size == 0:
            return None

        feats = []
        for ch in range(3):
            hist, _ = np.histogram(arr[:, :, ch], bins=16, range=(0, 256), density=True)
            feats.append(hist.astype(np.float32))

        vec = np.concatenate(feats, axis=0)
        norm = np.linalg.norm(vec)
        if norm <= 0:
            return None
        return vec / norm

    def _resolve_item_image_paths(self, item: AGMMUItem, image_root: Optional[Path]) -> List[Path]:
        images = item.content.get("images", []) or []
        out: List[Path] = []

        for raw in images:
            path_str = None
            if isinstance(raw, str):
                path_str = raw
            elif isinstance(raw, dict):
                path_str = raw.get("path") or raw.get("image") or raw.get("file")

            if not path_str:
                continue

            p = Path(path_str)
            if not p.is_absolute():
                if image_root is not None:
                    p = image_root / p
                elif self.kb_root is not None:
                    p = self.kb_root / p

            if p.exists() and p.is_file():
                out.append(p)

        return out

    def build_visual_index(self, image_root: Optional[str] = None, force: bool = False) -> int:
        """Build visual index from KB image paths. Returns number of indexed image entries."""
        if self.visual_index and not force:
            return len(self.visual_index)

        self.visual_index = []
        root = Path(image_root) if image_root else None

        for item in self.items:
            for p in self._resolve_item_image_paths(item, root):
                vec = self._compute_image_vector(p)
                if vec is None:
                    continue
                self.visual_index.append(
                    {
                        "faq_id": item.faq_id,
                        "species": item.species,
                        "image_path": str(p),
                        "vector": vec,
                    }
                )

        return len(self.visual_index)

    def search_by_image(
        self,
        query_image_path: str,
        species: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Retrieve nearest KB entries by image similarity (cosine over histogram vectors)."""
        qpath = Path(query_image_path)
        if not qpath.exists() or not qpath.is_file():
            return []

        if not self.visual_index:
            self.build_visual_index()
        if not self.visual_index:
            return []

        qvec = self._compute_image_vector(qpath)
        if qvec is None:
            return []

        species_norm = species.lower().strip() if species else None
        scored = []
        for row in self.visual_index:
            if species_norm and str(row.get("species", "")).lower().strip() != species_norm:
                continue
            vec = row.get("vector")
            if vec is None:
                continue
            sim = float(np.dot(qvec, vec))
            scored.append((sim, row))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:limit]
        out: List[Dict[str, Any]] = []
        for s, r in top:
            faq_id = str(r.get("faq_id", ""))
            facts = self.get_facts(faq_id=faq_id, limit=6)
            out.append(
                {
                    "faq_id": faq_id,
                    "species": r["species"],
                    "image_path": r["image_path"],
                    "image_score": s,
                    "matched_facts": [
                        {
                            "field": f.field,
                            "question": f.question,
                            "answer": f.answer,
                        }
                        for f in facts
                    ],
                }
            )
        return out
