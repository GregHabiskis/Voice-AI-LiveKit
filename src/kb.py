"""Local knowledge base built from the Pet Zone blog (petzone-khulna.netlify.app/blog).

Articles are stored as Markdown files under ``src/kb`` with a JSON index.
Search scores curated bilingual (English + Bengali) keywords per article, so
queries work in either script.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

KB_DIR = Path(__file__).parent / "kb"

# Curated discriminative keywords per article slug (English + Bengali).
# Generic words like "cat"/"pet" are deliberately excluded so they don't
# match every article.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "kakhon-biralke-vet-dakterer-kache-niye-jaben": (
        "vet",
        "veterinary",
        "veterinarian",
        "doctor",
        "emergency",
        "urgent",
        "ভেট",
        "ভেটেরিনারি",
        "ডাক্তার",
        "জরুরি",
    ),
    "biral-bishakto-kichu-kheye-felle-ki-korbo": (
        "poison",
        "poisoned",
        "poisonous",
        "toxic",
        "toxin",
        "ingested",
        "বিষ",
        "বিষাক্ত",
    ),
    "biraler-shashkoshto-hole-ki-korbo": (
        "breathing",
        "breathless",
        "breath",
        "respiratory",
        "panting",
        "শ্বাস",
        "শ্বাসকষ্ট",
    ),
    "biraler-kan-theke-moyla-ba-durgondho-ashar-karon": (
        "ear",
        "ears",
        "mites",
        "discharge",
        "otitis",
        "কান",
    ),
    "biraler-mukhe-durgondho-keno-hoy": (
        "mouth",
        "breath",
        "smell",
        "stink",
        "dental",
        "tartar",
        "মুখ",
        "দুর্গন্ধ",
    ),
    "biral-hotat-durbol-hoye-gele-ki-korbo": (
        "weak",
        "weakness",
        "tired",
        "fatigue",
        "collapse",
        "lethargic",
        "দুর্বল",
        "ক্লান্ত",
    ),
    "biraler-skin-disease-hole-ki-korbo": (
        "skin",
        "rash",
        "itch",
        "itching",
        "scab",
        "dermatitis",
        "চামড়া",
        "ত্বক",
        "চুলকানি",
    ),
    "biraler-lom-jhorar-karon-o-shomadhan": (
        "hair",
        "shedding",
        "shed",
        "bald",
        "fur",
        "moulting",
        "লোম",
        "পশম",
    ),
    "biral-keno-litter-box-er-baire-proshrab-kore": (
        "litter",
        "litterbox",
        "outside",
        "accident",
        "floor",
        "peeing",
        "লিটার",
    ),
    "biraler-proshrab-korte-koshto-hole-ki-korbo": (
        "urine",
        "urination",
        "pee",
        "peeing",
        "straining",
        "cystitis",
        "প্রস্রাব",
        "পেশাব",
    ),
    "biraler-khabare-hotat-oruchi-keno": (
        "appetite",
        "hungry",
        "overeating",
        "increased",
        "hunger",
        "much",
        "ক্ষুধা",
    ),
    "biralkhe-kakhon-vaccine-dite-hoy": (
        "vaccine",
        "vaccination",
        "shots",
        "rabies",
        "inoculation",
        "ভ্যাকসিন",
        "টিকা",
    ),
    "biraler-krimir-oushodh-deoyar-niyom": (
        "worm",
        "worms",
        "deworm",
        "deworming",
        "dewormer",
        "parasite",
        "কৃমি",
        "কৃমিনাশক",
    ),
    "biraler-shorire-ukun-ba-flea-hole-ki-korbo": (
        "flea",
        "fleas",
        "tick",
        "ticks",
        "parasite",
        "উকু",
        "পিঁপড়া",
    ),
    "biraler-chokh-diye-pani-pora-ba-puj-hoya": (
        "eye",
        "eyes",
        "watering",
        "teary",
        "conjunctivitis",
        "চোখ",
    ),
    "biraler-hachi-o-nak-diye-pani-pora": (
        "sneeze",
        "sneezing",
        "nose",
        "nasal",
        "runny",
        "sniffles",
        "হাঁচি",
        "নাক",
    ),
    "biraler-jor-bojhar-upay": (
        "fever",
        "temperature",
        "pyrexia",
        "chills",
        "জ্বর",
    ),
    "biral-bomi-korle-ki-korbo": (
        "vomit",
        "vomiting",
        "vomited",
        "throw",
        "throwing",
        "puke",
        "বমি",
    ),
    "keno-biral-khabar-khachche-na": (
        "eating",
        "refusing",
        "stopped",
        "food",
        "fasting",
        "not",
        "খাচ্ছে",
        "খাবার",
    ),
    "cat-having-diarrhea-after-feeding-new-cat-food": (
        "diarrhea",
        "diarrhoea",
        "loose",
        "stool",
        "poop",
        "new",
        "ডায়রিয়া",
        "পাতলা",
        "পায়খানা",
    ),
}


@dataclass(frozen=True)
class Article:
    slug: str
    title: str
    url: str
    body: str
    keywords: tuple[str, ...]


def _tokens(text: str) -> list[str]:
    parts = re.findall(r"[\w\u0980-\u09ff']+", text.lower())
    return [p for p in parts if len(p) >= 3]


def _keyword_matches(token: str, keyword: str) -> bool:
    if token == keyword:
        return True
    # Substring matching for morphology; Bengali words are short in chars.
    threshold = 4 if keyword.isascii() else 3
    if len(token) < threshold or len(keyword) < threshold:
        return False
    return keyword in token or token in keyword


@lru_cache(maxsize=1)
def load_articles() -> tuple[Article, ...]:
    index_path = KB_DIR / "_index.json"
    if not index_path.exists():
        return ()
    entries = json.loads(index_path.read_text(encoding="utf-8"))
    articles: list[Article] = []
    for entry in entries:
        slug = entry["slug"]
        path = KB_DIR / f"{slug}.md"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        # Strip the leading "# title" and "Source:" lines from the body.
        body = re.sub(r"^# .*\n+", "", text, count=1)
        body = re.sub(r"^Source: .*\n+", "", body, count=1).strip()
        articles.append(
            Article(
                slug=slug,
                title=entry["title"],
                url=entry["url"],
                body=body,
                keywords=KEYWORDS.get(slug, ()),
            )
        )
    return tuple(articles)


def search(query: str, limit: int = 1) -> list[Article]:
    """Return the best-matching articles for a query, best first."""
    q_tokens = _tokens(query)
    if not q_tokens:
        return []

    scored: list[tuple[int, Article]] = []
    for article in load_articles():
        score = 0
        for token in q_tokens:
            if any(_keyword_matches(token, kw) for kw in article.keywords):
                score += 1
        if score:
            scored.append((score, article))

    scored.sort(key=lambda pair: -pair[0])
    return [article for _, article in scored[:limit]]
