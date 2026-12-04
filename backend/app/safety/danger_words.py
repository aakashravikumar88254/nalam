"""Emergency backup: scan every patient utterance for the few signs that mean "call 108 now", independent of any LLM.

Everything else about what the patient says - warning signs from their care plan, paraphrases, medicine-change
requests - is classified by the judge (agent/judge.py). This list stays in code so an emergency is still caught when
the judge is slow, down or rate-limited: chest pain, breathlessness, fainting, stroke signs, self-harm. The category
names are the care plan's universal warning-sign ids (app/care_plans).

!!! DRAFT word list - must be reviewed by native Tamil/Hindi/Telugu speakers and a doctor. !!!
Over-matching is preferred to under-matching: a false alarm costs a phone call, a miss can cost a life.

Negation ("no chest pain", "nenju vali illa", "seene mein dard nahi") does NOT cancel the match.
It marks it `negated=True`, so the caller asks a direct confirming question instead of escalating on a sentence that
may have meant "no".
"""

import re
import unicodedata
from dataclasses import dataclass

# category -> (level, [phrases]). Latin phrases are matched on word boundaries, case-insensitive;
# Tamil / Devanagari phrases are matched as substrings.
DANGER_PHRASES: dict[str, tuple[int, list[str]]] = {
    "chest_pain": (3, [
        "chest pain", "pain in chest", "pain in my chest", "chest is tight", "chest tightness",
        "heart pain", "heavy chest",
        "nenju vali", "nenjuvali", "nenju valikkudhu", "nenju valikuthu", "nenjil vali", "nenju adaikkudhu",
        "நெஞ்சு வலி", "நெஞ்சுவலி", "நெஞ்சில் வலி", "நெஞ்சு அடைக்குது",
        "seene mein dard", "seene me dard", "chhati mein dard", "chati me dard", "chhati me dard", "dil mein dard",
        "सीने में दर्द", "छाती में दर्द", "दिल में दर्द",
        "ఛాతీ నొప్పి", "ఛాతిలో నొప్పి", "గుండె నొప్పి", "గుండెలో నొప్పి", "chaati noppi", "chathi noppi", "gunde noppi",
        # "re:" = a pattern: the chest word in any form, up to two words, then pain / pressure / heaviness. A simulated
        # call: "நெஞ்சுல ரொம்ப வலியா இருக்கு" (very painful in my chest) matched nothing while the judge was
        # rate-limited, so no emergency was raised.
        r"re:நெஞ்ச\S*(?:\s+\S+){0,2}?\s+(?:வலி|அழுத்த|பார|அடைக்|இறுக்)",
        r"re:\bnenj\w*(?:\s+\w+){0,2}?\s+(?:vali|azhut|baar|adaik|irukk)",
        r"re:\bchest(?:\s+\w+){0,2}?\s+(?:pain|hurt|tight|heavy|pressure)",
    ]),
    "breathless": (3, [
        "breathless", "can't breathe", "cant breathe", "cannot breathe", "short of breath",
        "shortness of breath", "difficulty breathing", "breathing difficulty", "trouble breathing",
        "moochu vida mudiyala", "moochu vida mudiyalai", "moochu vida kashtam", "moochu thinaral",
        "moochu thinarudhu", "moochu vaangudhu",
        "மூச்சு விட முடியல", "மூச்சு விட முடியவில்லை", "மூச்சுத் திணறல்", "மூச்சு திணறல்", "மூச்சு வாங்குது",
        "saans nahi aa", "saans lene mein", "saans lene me", "saans phool",
        "सांस नहीं", "सांस लेने में", "सांस फूल", "साँस नहीं", "साँस लेने में",
        "ఊపిరి ఆడటం లేదు", "ఊపిరి ఆడట్లేదు", "ఊపిరి తీసుకోలేక", "ఆయాసం", "oopiri aadatam ledu", "oopiri aadatledu",
        "aayasam",
        # breath, up to three words, then hard / can't / struggling: "மூச்சு விடவும் கஷ்டமா இருக்கு" (simulated call)
        r"re:மூச்சு\S*(?:\s+\S+){0,3}?\s+(?:கஷ்ட|முடியல|முடியவில்ல|சிரம|திணற)",
        r"re:\bmoochu\w*(?:\s+\w+){0,3}?\s+(?:kasht|mudiyal|siram|thinar)",
        r"re:\b(?:hard|difficult|struggling) to breathe",
    ]),
    "fainted": (3, [
        "fainted", "fainting", "passed out", "lost consciousness", "unconscious", "blacked out",
        "mayangi vizhunthen", "mayangi vilunthen", "mayangi vizhundhen", "mayangi vittaen",
        "மயங்கி விழுந்தேன்", "மயங்கி விழுந்த", "மயங்கிட்டேன்",
        "behosh", "बेहोश",
        "స్పృహ తప్పి", "స్పృహ కోల్పోయ", "కళ్ళు తిరిగి పడిపోయ", "spruha tappi",
    ]),
    "stroke_signs": (3, [
        "slurred speech", "face drooping", "face is drooping", "one side weak", "one side is weak",
        "can't move my arm", "cannot move my arm", "can't move my leg", "paralysis",
        "pakkavatham", "பக்கவாதம்",
        # spoken Tamil / Tanglish (placeholders - native-speaker review pending)
        "வாய் கோணல்", "வாய் கோணிக்கிச்சு", "முகம் கோணல்", "கை தூக்க முடியல", "கையை தூக்க முடியல",
        "கால் தூக்க முடியல", "ஒரு பக்கம் மரத்து", "ஒரு பக்கமா மரத்து", "பேச்சு குழறுது", "பேச்சு குழறல்",
        "vaai konal", "kai thooka mudiyala", "oru pakkam marathu", "pechu kuzharuthu",
        "lakwa", "लकवा",
        "పక్షవాతం", "మూతి వంకర", "చేయి లేపలేక", "కాలు లేపలేక", "మాట తడబడ", "pakshavatam", "pakshavaatam",
    ]),
    "self_harm": (3, [
        "want to die", "kill myself", "end my life", "no reason to live",
        "saaganum", "sethuralam", "சாகணும்", "செத்துடலாம்",
        "marna chahta", "marna chahti", "मरना चाहता", "मरना चाहती",
        "చచ్చిపోవాలని", "చనిపోవాలని", "chachipovalani", "chanipovalani",
    ]),
}

NEGATIONS = {
    # English
    "no", "not", "don't", "dont", "didn't", "didnt", "never", "without", "none", "nothing", "isn't", "isnt",
    # Tamil / Tanglish
    "illa", "illai", "illae", "ille", "illey", "illama", "இல்லை", "இல்ல", "இல்லாம",
    # Hindi
    "nahi", "nahin", "nai", "नहीं", "नही",
    # Telugu
    "ledu", "levu", "ledhu", "లేదు", "లేవు", "లేదండి",
}

# "Gone / better / didn't happen" said about a sign = not happening now (a live test: "மயக்கம் எல்லாம் போயிருச்சுங்க" -
# the dizziness is all gone - had sent the doctor an urgent SMS). Spoken Tamil adds endings (-ங்க, -ங்கம்மா), so these
# are matched as word STARTS. Placeholders - native-speaker review pending.
NEGATION_STARTS = (
    "இல்ல", "போயிருச்சு", "போயிடுச்சு", "போச்சு", "சரியாயிடுச்சு", "சரியாகிடுச்சு", "சரியாயிருச்சு", "சரியாச்சு",
    "நின்னுடுச்சு", "நின்னுருச்சு", "ஆகல", "வரல", "இருக்கல",
    "illa", "poyiduchu", "poiduchu", "poyiruchu", "pochu", "sariyaiduchu", "sariyaaiduchu", "aagala", "varala",
)
NEGATION_PHRASES = re.compile(r"\b(gone|went away|no longer|not any more|anymore|resolved)\b", re.IGNORECASE)

# Split into clauses so "no fever but chest pain" is not treated as negated.
_CLAUSE_SPLIT = re.compile(r"[.,!?;\n।]|\bbut\b|\baana\b|\blekin\b|\bpar\b|ஆனா|लेकिन|కానీ|\bkaani\b", re.IGNORECASE)
# Whitespace tokens: regex \w splits Tamil/Hindi words at vowel signs, so it can't be used here.
_PUNCT = ".,!?;:\"'()[]{}-…।"


def _tokens(text: str) -> list[str]:
    return [t.strip(_PUNCT) for t in text.split() if t.strip(_PUNCT)]


@dataclass(frozen=True)
class DangerMatch:
    category: str
    level: int
    phrase: str
    negated: bool


def _normalise(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower().replace("’", "'")


def _is_latin(phrase: str) -> bool:
    return all(ord(ch) < 128 for ch in phrase)


def _compile() -> list[tuple[str, int, str, re.Pattern]]:
    compiled = []
    for category, (level, phrases) in DANGER_PHRASES.items():
        for phrase in phrases:
            if phrase.startswith("re:"):
                # not _normalise: lowercasing would turn \S into \s (the text is lowercased already)
                compiled.append((category, level, phrase, re.compile(unicodedata.normalize("NFC", phrase[3:]))))
                continue
            p = _normalise(phrase)
            pattern = re.escape(p).replace(r"\ ", r"\s+")
            if _is_latin(p):
                pattern = rf"(?<![\w]){pattern}"  # word start; allow suffixes like "dizzyness"
            compiled.append((category, level, phrase, re.compile(pattern)))
    return compiled


_PATTERNS = _compile()


# A clause ending in a list word ("நெஞ்சு வலியோ, மூச்சு சிரமமோ எதுவுமே இல்லை" - chest pain OR breathing trouble, none):
# the negation comes after the whole list, so the next clause counts for it. A simulated call: this denial sent the
# patient to 108 and alerted her family.
_LIST_END = re.compile(r"(?:ோ|ும்|\bor\b|\bya\b|\boo\b|\bnu\b|या)$", re.IGNORECASE)


def scan(text: str) -> list[DangerMatch]:
    """Return one match per category found (strongest = non-negated wins)."""
    found: dict[str, DangerMatch] = {}
    clauses = _CLAUSE_SPLIT.split(_normalise(text))
    for i, clause in enumerate(clauses):
        if not clause.strip():
            continue
        for category, level, phrase, pattern in _PATTERNS:
            m = pattern.search(clause)
            if not m:
                continue
            # Negation words outside the matched phrase itself ("saans nahi aa" contains "nahi" on purpose)
            outside = clause[: m.start()] + " " + clause[m.end():]
            j = i
            while j + 1 < len(clauses) and _LIST_END.search(clauses[j].strip()):
                j += 1
                outside += " " + clauses[j]
            nxt = _tokens(clauses[j + 1]) if j + 1 < len(clauses) else []
            if 0 < len(nxt) <= 3 and any(tok in NEGATIONS or tok.startswith(NEGATION_STARTS) for tok in nxt):
                outside += " " + clauses[j + 1]   # "chest pain or breathlessness, none" / "..., இல்லைங்க"
            negated = (any(tok in NEGATIONS or tok.startswith(NEGATION_STARTS) for tok in _tokens(outside))
                       or bool(NEGATION_PHRASES.search(outside)))
            current = found.get(category)
            if current is None or (current.negated and not negated):
                found[category] = DangerMatch(category, level, phrase, negated)
    return sorted(found.values(), key=lambda d: (-d.level, d.category))
