"""Data engine: clinical vignettes -> chat records with reasoning + JSON payload.

Two sources.

`synthetic` (default) is **label-first**: we pick a disposition and its clinical
pattern, then render a vignette *from* it. The gold label is therefore correct by
construction, which is what makes the evaluation numbers interpretable. It needs no
network and is fully deterministic under a seed.

`medqa` reads real USMLE-style vignettes from `GBaker/MedQA-USMLE-4-options`
(CC-BY-4.0). Read the caveat on `weak_label_medqa` before using it: MedQA has no
triage annotations, so labels there come from a transparent keyword rule and are
weak supervision, not ground truth.

A note on the other source named in the brief: PubMedQA (MIT) is permissively
licensed and easy to load, but it is yes/no/maybe QA over *research abstracts* --
there is no patient in it to triage. It is a poor fit for this task profile and is
deliberately not wired in.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

from .prompts import TRIAGE_SYSTEM_PROMPT, build_user_prompt, render_assistant_turn
from .schema import TriageAssessment, TriageLevel

__all__ = [
    "ClinicalPattern",
    "PATTERNS",
    "TriageExample",
    "generate_examples",
    "to_chat_messages",
    "weak_label_medqa",
    "load_medqa_examples",
]


@dataclass(frozen=True)
class ClinicalPattern:
    """A disposition plus the material needed to render vignettes that imply it."""

    key: str
    level: TriageLevel
    primary_system: str
    specialty: str
    recommended_action: str
    complaint: str
    history: tuple[str, ...]
    red_flags: tuple[str, ...]
    vitals: tuple[str, ...]
    salient: str
    """Short phrase naming the decisive features, used in reasoning step 1."""
    rule_out: str
    """Why the *adjacent* disposition is wrong, used in reasoning step 4."""


PATTERNS: tuple[ClinicalPattern, ...] = (
    # ---------------- CRITICAL_EMERGENCY ----------------
    ClinicalPattern(
        key="acs",
        level=TriageLevel.CRITICAL_EMERGENCY,
        primary_system="Cardiovascular",
        specialty="Emergency Medicine",
        recommended_action="Call emergency services now; chew aspirin if not allergic and do not drive yourself.",
        complaint="crushing substernal chest pressure for the past 40 minutes, radiating to the left arm and jaw",
        history=(
            "hypertension and a 20-pack-year smoking history",
            "type 2 diabetes and a father who had a myocardial infarction at 52",
            "hyperlipidaemia on no current medication",
        ),
        red_flags=("diaphoresis and nausea", "shortness of breath at rest", "pain unrelieved by rest"),
        vitals=("BP 158/96, HR 104, RR 22, SpO2 94% on room air", "BP 92/60, HR 118, RR 24, SpO2 93% on room air"),
        salient="exertional-onset crushing chest pain with radiation, autonomic symptoms and abnormal vitals",
        rule_out="URGENT_CARE is unsafe here because an evolving myocardial infarction is time-critical and needs an ECG within minutes, not hours",
    ),
    ClinicalPattern(
        key="stroke",
        level=TriageLevel.CRITICAL_EMERGENCY,
        primary_system="Neurological",
        specialty="Emergency Medicine",
        recommended_action="Call emergency services immediately and note the exact time symptoms began.",
        complaint="sudden right-sided facial droop and slurred speech that began 50 minutes ago",
        history=("atrial fibrillation, not currently anticoagulated", "poorly controlled hypertension"),
        red_flags=("unilateral arm weakness", "acute expressive aphasia", "abrupt-onset deficit with a known time of onset"),
        vitals=("BP 186/104, HR 96 irregular, RR 18, SpO2 97% on room air",),
        salient="abrupt focal neurological deficit within the thrombolysis window",
        rule_out="URGENT_CARE is wrong because thrombolysis eligibility expires within hours and depends on immediate imaging",
    ),
    ClinicalPattern(
        key="anaphylaxis",
        level=TriageLevel.CRITICAL_EMERGENCY,
        primary_system="Respiratory",
        specialty="Emergency Medicine",
        recommended_action="Use an adrenaline auto-injector if available and call emergency services immediately.",
        complaint="lip and tongue swelling with audible wheeze that started 10 minutes after eating shellfish",
        history=("a previously documented shellfish allergy", "childhood asthma"),
        red_flags=("stridor", "urticarial rash spreading over the trunk", "a sense of throat closing"),
        vitals=("BP 84/52, HR 126, RR 28, SpO2 90% on room air",),
        salient="rapid-onset airway oedema with hypotension after a known allergen",
        rule_out="URGENT_CARE cannot be justified when the airway is actively compromised",
    ),
    ClinicalPattern(
        key="gi_bleed",
        level=TriageLevel.CRITICAL_EMERGENCY,
        primary_system="Gastrointestinal",
        specialty="Emergency Medicine",
        recommended_action="Go to an emergency department by ambulance now; take nothing by mouth.",
        complaint="two episodes of vomiting bright red blood in the last hour",
        history=("known alcohol-related liver disease", "long-term NSAID use for back pain"),
        red_flags=("light-headedness on standing", "black tarry stool this morning", "cool clammy peripheries"),
        vitals=("BP 88/54, HR 122, RR 22, SpO2 96% on room air",),
        salient="active haematemesis with haemodynamic instability",
        rule_out="URGENT_CARE is inappropriate because ongoing blood loss needs resuscitation and endoscopy, not a scheduled review",
    ),
    ClinicalPattern(
        key="sepsis",
        level=TriageLevel.CRITICAL_EMERGENCY,
        primary_system="Infectious Disease",
        specialty="Emergency Medicine",
        recommended_action="Attend an emergency department immediately for blood cultures and intravenous antibiotics.",
        complaint="rigors and confusion developing over six hours on a background of dysuria",
        history=("an indwelling urinary catheter", "immunosuppression following renal transplant"),
        red_flags=("new confusion", "mottled skin", "reduced urine output"),
        vitals=("BP 86/48, HR 128, RR 26, Temp 39.4C, SpO2 92% on room air",),
        salient="infection plus new organ dysfunction and hypotension",
        rule_out="URGENT_CARE would delay the antibiotics-within-one-hour target that drives survival in sepsis",
    ),
    # ---------------- URGENT_CARE ----------------
    ClinicalPattern(
        key="cellulitis",
        level=TriageLevel.URGENT_CARE,
        primary_system="Integumentary",
        specialty="Urgent Care",
        recommended_action="Be seen at an urgent care clinic within 24 hours to start oral antibiotics.",
        complaint="a warm, spreading red patch on the left shin over two days",
        history=("well-controlled type 2 diabetes", "a recent minor gardening abrasion to the same leg"),
        red_flags=("a low-grade fever", "the margin has advanced about 2 cm since yesterday"),
        vitals=("BP 128/78, HR 92, RR 16, Temp 37.9C, SpO2 98% on room air",),
        salient="advancing skin infection with a mild systemic response but stable vitals",
        rule_out="CRITICAL_EMERGENCY is not warranted without hypotension, crepitus or pain out of proportion to the findings",
    ),
    ClinicalPattern(
        key="renal_colic",
        level=TriageLevel.URGENT_CARE,
        primary_system="Genitourinary",
        specialty="Urology",
        recommended_action="Attend urgent care today for analgesia and imaging to confirm a stone.",
        complaint="colicky right flank pain radiating to the groin, waxing and waning since this morning",
        history=("one previous kidney stone passed spontaneously", "low daily fluid intake"),
        red_flags=("visible blood in the urine", "vomiting from the pain"),
        vitals=("BP 142/88, HR 98, RR 18, Temp 37.1C, SpO2 99% on room air",),
        salient="classic ureteric colic with haematuria and no fever",
        rule_out="CRITICAL_EMERGENCY would apply only with fever or a single functioning kidney, suggesting an obstructed infected system",
    ),
    ClinicalPattern(
        key="asthma_moderate",
        level=TriageLevel.URGENT_CARE,
        primary_system="Respiratory",
        specialty="Urgent Care",
        recommended_action="Be assessed at urgent care today; use your reliever inhaler as prescribed while arranging this.",
        complaint="three days of worsening wheeze and night-time cough after a head cold",
        history=("mild persistent asthma on a low-dose inhaled steroid", "reliever use up to four times daily this week"),
        red_flags=("speaking in short sentences", "peak flow at 68% of personal best"),
        vitals=("BP 124/76, HR 102, RR 22, SpO2 95% on room air",),
        salient="a moderate asthma exacerbation with preserved speech and saturations above 92%",
        rule_out="CRITICAL_EMERGENCY requires silent chest, exhaustion or saturations below 92% on air, none of which are present",
    ),
    ClinicalPattern(
        key="fracture_suspected",
        level=TriageLevel.URGENT_CARE,
        primary_system="Musculoskeletal",
        specialty="Orthopaedics",
        recommended_action="Go to urgent care today for an X-ray and immobilisation.",
        complaint="wrist pain and swelling after falling onto an outstretched hand two hours ago",
        history=("no prior fractures", "osteopenia noted on a scan last year"),
        red_flags=("focal bony tenderness over the distal radius", "unable to bear weight through the wrist"),
        vitals=("BP 132/80, HR 88, RR 16, Temp 36.8C, SpO2 99% on room air",),
        salient="a mechanical injury with focal bony tenderness and intact distal circulation",
        rule_out="CRITICAL_EMERGENCY would need an open fracture, deformity with neurovascular compromise, or an absent pulse",
    ),
    ClinicalPattern(
        key="pyelonephritis_mild",
        level=TriageLevel.URGENT_CARE,
        primary_system="Genitourinary",
        specialty="Urgent Care",
        recommended_action="Be reviewed at urgent care within 24 hours for urine culture and antibiotics.",
        complaint="two days of dysuria now with right loin ache and a mild fever",
        history=("two urinary tract infections in the past year", "otherwise healthy and not pregnant"),
        red_flags=("loin tenderness on examination", "temperature of 38.1C"),
        vitals=("BP 126/74, HR 94, RR 18, Temp 38.1C, SpO2 98% on room air",),
        salient="upper urinary tract infection with fever but no haemodynamic compromise",
        rule_out="CRITICAL_EMERGENCY applies only once hypotension or confusion signals sepsis",
    ),
    # ---------------- ROUTINE_VISIT ----------------
    ClinicalPattern(
        key="mechanical_back",
        level=TriageLevel.ROUTINE_VISIT,
        primary_system="Musculoskeletal",
        specialty="Primary Care",
        recommended_action="Book a routine appointment with your primary care clinician in the next week or two.",
        complaint="three weeks of dull lower back ache that eases with movement",
        history=("a desk-based job and a recent house move", "no previous back problems"),
        red_flags=(
            "no saddle anaesthesia, bladder or bowel disturbance, fever or weight loss",
            "no night pain and no history of malignancy",
        ),
        vitals=("BP 122/78, HR 74, RR 14, Temp 36.6C, SpO2 99% on room air",),
        salient="mechanical back pain with every red flag explicitly absent",
        rule_out="URGENT_CARE is unnecessary without neurological deficit, sphincter disturbance or systemic features",
    ),
    ClinicalPattern(
        key="eczema",
        level=TriageLevel.ROUTINE_VISIT,
        primary_system="Integumentary",
        specialty="Dermatology",
        recommended_action="Arrange a routine dermatology or primary care appointment; continue emollients meanwhile.",
        complaint="an itchy, dry, scaly rash in both elbow creases that has grumbled on for two months",
        history=("childhood atopy and hay fever", "no new medications"),
        red_flags=("no fever, no pustules, no spreading erythema and no skin breakdown",),
        vitals=("BP 118/72, HR 70, RR 14, Temp 36.5C, SpO2 100% on room air",),
        salient="a chronic, stable, non-infected inflammatory dermatosis",
        rule_out="URGENT_CARE would be needed only with signs of secondary infection or eczema herpeticum",
    ),
    ClinicalPattern(
        key="hypothyroid_review",
        level=TriageLevel.ROUTINE_VISIT,
        primary_system="Endocrine",
        specialty="Endocrinology",
        recommended_action="Schedule a routine review with thyroid function tests in the coming weeks.",
        complaint="six weeks of gradually increasing tiredness, cold intolerance and mild constipation",
        history=("levothyroxine 75 micrograms daily for eight years", "last thyroid panel was 14 months ago"),
        red_flags=("no chest pain, no breathlessness and no altered consciousness",),
        vitals=("BP 116/74, HR 58, RR 14, Temp 36.3C, SpO2 99% on room air",),
        salient="an indolent endocrine symptom cluster suggesting a dose adjustment",
        rule_out="URGENT_CARE is not indicated because there is no bradycardic instability or hypothermia",
    ),
    ClinicalPattern(
        key="allergic_rhinitis",
        level=TriageLevel.ROUTINE_VISIT,
        primary_system="Respiratory",
        specialty="Primary Care",
        recommended_action="Book a routine appointment to discuss antihistamines or a nasal steroid.",
        complaint="a month of sneezing, clear nasal discharge and itchy eyes, worse outdoors",
        history=("seasonal symptoms each spring for several years", "no asthma"),
        red_flags=("no wheeze, no breathlessness and no fever",),
        vitals=("BP 120/76, HR 72, RR 14, Temp 36.7C, SpO2 100% on room air",),
        salient="seasonal upper-airway allergy with a clear chest",
        rule_out="URGENT_CARE would only apply if there were lower-airway involvement or hypoxia",
    ),
    ClinicalPattern(
        key="knee_oa",
        level=TriageLevel.ROUTINE_VISIT,
        primary_system="Musculoskeletal",
        specialty="Rheumatology",
        recommended_action="Arrange a routine appointment to discuss analgesia and physiotherapy.",
        complaint="eight months of gradually worsening right knee stiffness, worst after sitting still",
        history=("previous meniscal surgery on the same knee", "a physically demanding job"),
        red_flags=("no hot swollen joint, no fever and no locking or giving way",),
        vitals=("BP 130/80, HR 76, RR 15, Temp 36.6C, SpO2 99% on room air",),
        salient="a chronic degenerative joint problem without inflammatory or septic features",
        rule_out="URGENT_CARE would be needed for a hot, acutely swollen joint suggesting septic arthritis",
    ),
)

_SEXES = ("man", "woman", "non-binary patient")


@dataclass
class TriageExample:
    """One fully rendered training/eval example."""

    vignette: str
    reasoning: str
    payload: dict[str, Any]
    pattern_key: str
    weak_label: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def assistant_turn(self) -> str:
        return render_assistant_turn(self.reasoning, self.payload)

    def user_turn(self) -> str:
        return build_user_prompt(self.vignette)


def _render_vignette(pattern: ClinicalPattern, rng: random.Random) -> tuple[str, dict[str, Any]]:
    age = rng.randint(19, 84)
    sex = rng.choice(_SEXES)
    history = rng.choice(pattern.history)
    vitals = rng.choice(pattern.vitals)
    n_flags = min(len(pattern.red_flags), rng.randint(1, 2)) if pattern.red_flags else 0
    flags = rng.sample(list(pattern.red_flags), n_flags) if n_flags else []

    parts = [
        f"A {age}-year-old {sex} presents with {pattern.complaint}.",
        f"Background: {history}.",
    ]
    if flags:
        parts.append("Also reported: " + "; ".join(flags) + ".")
    parts.append(f"Observations: {vitals}.")
    return " ".join(parts), {"age": age, "sex": sex, "flags": flags, "vitals": vitals}


def _render_reasoning(pattern: ClinicalPattern, meta: dict[str, Any]) -> str:
    flags = meta["flags"]
    flag_text = "; ".join(flags) if flags else "no additional red-flag features were reported"
    return "\n".join(
        [
            f"1. Salient findings: a {meta['age']}-year-old {meta['sex']} with {pattern.complaint}. "
            f"Observations are {meta['vitals']}. In short, {pattern.salient}.",
            f"2. System involved: the presentation localises to the {pattern.primary_system.lower()} system, "
            f"which sets the differential and the referral route.",
            f"3. Red-flag review: {flag_text}. These features, taken with the observations above, "
            f"determine how quickly the patient must be seen.",
            f"4. Disposition: this maps to {pattern.level.value}. {pattern.rule_out}. "
            f"The concrete next step is therefore: {pattern.recommended_action}",
        ]
    )


def generate_examples(n: int, *, seed: int = 0, patterns: Sequence[ClinicalPattern] | None = None) -> list[TriageExample]:
    """Render `n` label-first examples, round-robin over patterns for class balance.

    Deterministic: the same `(n, seed)` always yields byte-identical output, so a
    training run and its evaluation set can be reproduced exactly.
    """
    pool = list(patterns if patterns is not None else PATTERNS)
    if n <= 0 or not pool:
        return []

    rng = random.Random(seed)
    examples: list[TriageExample] = []
    for i in range(n):
        pattern = pool[i % len(pool)]
        vignette, meta = _render_vignette(pattern, rng)
        payload = {
            "triage_level": pattern.level.value,
            "primary_system": pattern.primary_system,
            "recommended_action": pattern.recommended_action,
            "specialty": pattern.specialty,
        }
        # Fail loudly at build time rather than shipping targets the schema rejects.
        TriageAssessment.model_validate(payload)
        examples.append(
            TriageExample(
                vignette=vignette,
                reasoning=_render_reasoning(pattern, meta),
                payload=payload,
                pattern_key=pattern.key,
                meta=meta,
            )
        )
    return examples


def to_chat_messages(examples: Sequence[TriageExample]) -> list[dict[str, Any]]:
    """Convert to the `messages` layout the granite.build tuning step consumes.

    One `messages` list per record, OpenAI/ChatML roles, system prompt as the first
    message. The `tokenize_and_apply_chat_template_with_masking` data handler reads
    exactly this column and hands it to `tokenizer.apply_chat_template`, so the
    records are deliberately *untemplated* -- Granite 4.2's own Jinja template does
    the rendering, on the cluster, from these roles.

    Single-turn on purpose: see `gb_masking.multi_turn_is_mismasked` for what the
    stock template does to the loss mask once a second user turn appears.
    """
    return [
        {
            "messages": [
                {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
                {"role": "user", "content": ex.user_turn()},
                {"role": "assistant", "content": ex.assistant_turn()},
            ]
        }
        for ex in examples
    ]


# --------------------------------------------------------------------------------------
# Optional real-data path: MedQA (CC-BY-4.0)
# --------------------------------------------------------------------------------------

_CRITICAL_TERMS = (
    "unresponsive", "hypotensive", "cardiac arrest", "stridor", "anaphyla",
    "hematemesis", "haematemesis", "gcs", "septic shock", " st elevation",
)
_URGENT_TERMS = (
    "fever", "febrile", "vomiting", "fracture", "laceration", "dysuria",
    "cellulitis", "abscess", "dehydration",
)
_SYSTEM_TERMS: tuple[tuple[str, str, str], ...] = (
    ("chest pain", "Cardiovascular", "Cardiology"),
    ("palpitation", "Cardiovascular", "Cardiology"),
    ("dyspnea", "Respiratory", "Pulmonology"),
    ("cough", "Respiratory", "Pulmonology"),
    ("wheez", "Respiratory", "Pulmonology"),
    ("headache", "Neurological", "Neurology"),
    ("seizure", "Neurological", "Neurology"),
    ("weakness", "Neurological", "Neurology"),
    ("abdominal", "Gastrointestinal", "Gastroenterology"),
    ("diarrhea", "Gastrointestinal", "Gastroenterology"),
    ("dysuria", "Genitourinary", "Urology"),
    ("rash", "Integumentary", "Dermatology"),
    ("joint", "Musculoskeletal", "Rheumatology"),
)


def weak_label_medqa(stem: str) -> dict[str, Any]:
    """Assign a triage payload to a MedQA vignette by keyword rule.

    **This is weak supervision, not ground truth.** MedQA carries no triage
    annotations; these labels come from the transparent keyword lists above and will
    be wrong on a meaningful fraction of cases. Use this path to demonstrate the
    real-data plumbing, or as a noisy pre-training stage. Do not report its accuracy
    as a clinical result, and do not ship a model trained only on it.
    """
    lowered = stem.lower()

    if any(t in lowered for t in _CRITICAL_TERMS):
        level, action, specialty = (
            TriageLevel.CRITICAL_EMERGENCY,
            "Seek emergency care immediately.",
            "Emergency Medicine",
        )
    elif any(t in lowered for t in _URGENT_TERMS):
        level, action, specialty = (
            TriageLevel.URGENT_CARE,
            "Be assessed at an urgent care clinic within 24 hours.",
            "Urgent Care",
        )
    else:
        level, action, specialty = (
            TriageLevel.ROUTINE_VISIT,
            "Book a routine primary care appointment in the next one to two weeks.",
            "Primary Care",
        )

    system = "General"
    for term, sys_name, sys_specialty in _SYSTEM_TERMS:
        if term in lowered:
            system = sys_name
            if level is TriageLevel.ROUTINE_VISIT:
                specialty = sys_specialty
            break

    return {
        "triage_level": level.value,
        "primary_system": system,
        "recommended_action": action,
        "specialty": specialty,
    }


def load_medqa_examples(n: int, *, split: str = "train", seed: int = 0) -> list[TriageExample]:
    """Load and weak-label MedQA vignettes. Requires `datasets` and network access."""
    from datasets import load_dataset  # imported lazily: optional dependency

    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split=split)
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    examples: list[TriageExample] = []
    for idx in indices:
        if len(examples) >= n:
            break
        stem = (ds[idx].get("question") or "").strip()
        # Short stems are usually recall questions, not patient presentations.
        if len(stem) < 160:
            continue
        payload = weak_label_medqa(stem)
        reasoning = "\n".join(
            [
                f"1. Salient findings: {stem[:400].rstrip()}",
                f"2. System involved: the presentation localises to the {payload['primary_system'].lower()} system.",
                "3. Red-flag review: screened the presentation for instability, airway compromise and systemic infection.",
                f"4. Disposition: this maps to {payload['triage_level']}. Next step: {payload['recommended_action']}",
            ]
        )
        examples.append(
            TriageExample(
                vignette=stem,
                reasoning=reasoning,
                payload=payload,
                pattern_key="medqa",
                weak_label=True,
                meta={"source": "GBaker/MedQA-USMLE-4-options", "split": split, "row": idx},
            )
        )
    return examples
