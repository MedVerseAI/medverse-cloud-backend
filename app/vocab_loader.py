import json
from pathlib import Path

DEFAULT_ANATOMY_TERMS = [
    "hippocampus",
    "amygdala",
    "precentral gyrus",
    "postcentral gyrus",
    "corpus callosum",
    "cerebellum",
    "medulla oblongata",
    "hypothalamus",
    "thalamus",
    "substantia nigra",
    "basal ganglia",
    "foramen magnum",
    "cervical vertebrae",
    "thoracic vertebrae",
    "lumbar vertebrae",
    "aortic arch",
    "pulmonary artery",
    "trachea",
    "bronchi",
    "duodenum",
]


def load_anatomy_keyterms(
    manifest_path: str = "data/manifest.json",
    limit: int | None = None,
) -> list[str]:
    """Extract unique anatomical structure names from manifest.json for STT boosting."""
    path = Path(manifest_path)
    if not path.exists():
        path = Path(__file__).resolve().parent.parent / manifest_path
    if not path.exists():
        return DEFAULT_ANATOMY_TERMS

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            items = raw.get("structures") or raw.get("pieces") or list(raw.values())
            if isinstance(items, dict):
                items = list(items.values())
        elif isinstance(raw, list):
            items = raw
        else:
            return DEFAULT_ANATOMY_TERMS

        terms: list[str] = []
        seen: set[str] = set()

        for item in items:
            if not isinstance(item, dict):
                continue
            label = item.get("label") or item.get("name") or item.get("title") or ""
            clean = " ".join(str(label).replace("_", " ").split()).strip().lower()
            if len(clean) >= 2 and clean not in seen:
                seen.add(clean)
                terms.append(clean)
            if limit is not None and len(terms) >= limit:
                break

        return terms if terms else DEFAULT_ANATOMY_TERMS
    except Exception:
        return DEFAULT_ANATOMY_TERMS


ARABIC_ANATOMY_MAP: dict[str, str] = {
    "hippocampus": "الحصين",
    "cerebellum": "المخيخ",
    "cerebrum": "المخ",
    "cerebral cortex": "القشرة المخية",
    "amygdala": "اللوزة الدماغية",
    "thalamus": "المهاد",
    "hypothalamus": "تحت المهاد",
    "brain stem": "جذع الدماغ",
    "brainstem": "جذع الدماغ",
    "medulla oblongata": "النخاع المستطيل",
    "pons": "الجسر",
    "midbrain": "الدماغ المتوسط",
    "spinal cord": "الحبل الشوكي",
    "corpus callosum": "الجسم الثفني",
    "pineal body": "الغدة الصنوبرية",
    "putamen": "البطامة",
    "caudate nucleus": "النواة الذنبية",
    "globus pallidus": "الكرة الشاحبة",
    "insula": "الفص الجزيري",
    "fornix": "القبو الدماغي",
    "heart": "القلب",
    "lung": "الرئة",
    "liver": "الكبد",
    "kidney": "الكلية",
    "stomach": "المعدة",
    "pancreas": "البنكرياس",
    "spleen": "الطحال",
    "esophagus": "المريء",
    "duodenum": "الاثنا عشر",
    "colon": "القولون",
    "rectum": "المستقيم",
    "gallbladder": "المرارة",
    "trachea": "القصبة الهوائية",
    "aorta": "الشريان الأورطي",
    "abdominal aorta": "الشريان الأورطي البطني",
    "arch of aorta": "قوس الأورطي",
    "ascending aorta": "الشريان الأورطي الصاعد",
    "descending aorta": "الشريان الأورطي النازل",
    "superior vena cava": "الوريد الأجوف العلوي",
    "inferior vena cava": "الوريد الأجوف السفلي",
    "pulmonary artery": "الشريان الرئوي",
    "coronary artery": "الشريان التاجي",
    "clavicle": "الترقوة",
    "scapula": "لوح الكتف",
    "sternum": "عظمة القص",
    "femur": "عظمة الفخذ",
    "humerus": "عظمة العضد",
    "mandible": "الفك السفلي",
    "maxilla": "الفك العلوي",
    "sacrum": "العجز",
    "cecum": "الأعور",
    "jejunum": "الصائم",
    "ileum": "اللفائفي",
    "atlas": "فقرة الأطلس",
    "axis": "فقرة المحور",
    "diaphragm": "الحجاب الحاجز",
    "skull": "الجمجمة",
}

ARABIC_COMMAND_TERMS: list[str] = [
    "وريني",
    "اعمل زوم",
    "خبي",
    "فين مكان",
    "أظهر لي",
    "قم بتكبير",
    "اعزل",
    "المخيخ",
    "الحصين",
    "اللوزة الدماغية",
    "المهاد",
    "تحت المهاد",
    "جذع الدماغ",
    "الحبل الشوكي",
    "القلب",
    "الرئة",
    "الكبد",
    "الكلية",
    "المعدة",
    "الشريان الأورطي",
    "القصبة الهوائية",
    "الترقوة",
]

_SORTED_ARABIC_KEYS = sorted(ARABIC_ANATOMY_MAP.keys(), key=len, reverse=True)


def _is_feminine_arabic(ar_phrase: str) -> bool:
    first_word = ar_phrase.split()[0] if ar_phrase else ""
    return ar_phrase.endswith("ة") or first_word.endswith("ة")


def translate_organ_to_arabic(organ: str) -> str:
    """Map an anatomical term to Arabic, falling back to the English term for code-switching."""
    clean = " ".join(str(organ).replace("_", " ").split()).strip().lower()
    if not clean:
        return clean

    if clean in ARABIC_ANATOMY_MAP:
        return ARABIC_ANATOMY_MAP[clean]

    for prefix, masc, fem in (
        ("left ", "الأيسر", "اليسرى"),
        ("right ", "الأيمن", "اليمنى"),
    ):
        if clean.startswith(prefix):
            rest = clean[len(prefix):]
            if rest in ARABIC_ANATOMY_MAP:
                ar_base = ARABIC_ANATOMY_MAP[rest]
                adj = fem if _is_feminine_arabic(ar_base) else masc
                return f"{ar_base} {adj}"

    for key in _SORTED_ARABIC_KEYS:
        if key in clean:
            return ARABIC_ANATOMY_MAP[key]

    return clean