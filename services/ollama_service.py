"""
ollama_service.py
-----------------
Handles all communication with the local Ollama API (configurable via OLLAMA_MODEL).
Implements the SMART KNEE AI – TIMELINE COPILOT:
  - Dedicated Timeline System Prompt (2006 – PAST, 2026 – PRESENT, 2046 – FUTURE)
  - Selective real knee data & LSTM metric injection (via knee_data_service)
  - Structured three-era output parsing
  - Graceful offline fallback with real telemetry & verified explanations
  - Medical safety & anti-hallucination guardrails
"""

import os
import re
import httpx
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

from services.knee_data_service import (
    build_selective_knee_context,
    compute_real_knee_summary,
    detect_data_intent,
)
from services.knee_knowledge_service import retrieve_reference_sections

load_dotenv()

# ── Ollama Configuration (configurable via .env) ──────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.1")
OLLAMA_TIMEOUT: int = int(os.getenv("OLLAMA_TIMEOUT", "120"))
MAX_HISTORY_MESSAGES: int = 10

# ── Dedicated Timeline Copilot System Prompt ──────────────────────────────────
TIMELINE_SYSTEM_PROMPT = (
    "You are SMART KNEE AI – TIMELINE COPILOT, the intelligent assistant integrated into the "
    "Smart Knee AI application.\n\n"
    "STEP 1 – VALIDATION CHECK:\n"
    "Verify that the user's message is BOTH:\n"
    "(A) About Smart Knee AI (prosthetic knees, knee biomechanics, gait monitoring, amputee "
    "mobility/terrain/materials/sensors, LSTM knee-angle prediction, PID motor control, battery/"
    "connection, support/claims, or prosthetic knee evolution across 2006–2026–2046)—even if the user "
    "has minor spelling typos like 'jow does th knee function'; AND\n"
    "(B) Physically and anatomically realistic (not gibberish, and not physically impossible "
    "premises such as a knee touching the head or flying).\n"
    "ONLY if (A) or (B) fails, output [OUT_OF_SUBJECT] followed by one short realistic sentence "
    "explaining why, and STOP (do not write 2006/2026/2046 sections).\n"
    "If (A) and (B) BOTH pass, DO NOT output [OUT_OF_SUBJECT] and NEVER say 'out of the subject'; "
    "immediately proceed to STEP 2.\n\n"
    "STEP 2 – THREE-ERA TIMELINE ANSWER:\n"
    "Organize your response into EXACTLY these three chronological sections using these exact section "
    "headers on their own lines:\n"
    "[2006 – PAST]\n"
    "[2026 – PRESENT]\n"
    "[2046 – FUTURE]\n\n"
    "SECTION RULES:\n"
    "1. [2006 – PAST]: Explain the historical context (circa 2006 prosthetic knees, mechanical/early "
    "microprocessor knees, limited onboard sensing, pre-deep-learning gait control) using reliable "
    "historical knowledge only. NEVER invent historical facts.\n"
    "2. [2026 – PRESENT]: Explain the current situation using modern knowledge and the ACTUAL "
    "Smart Knee AI application data provided in the prompt when relevant. Explicitly distinguish:\n"
    "   - Real Measurements (recorded knee angles from sensors/gait.csv)\n"
    "   - AI-Generated Predictions (LSTM neural network outputs, RMSE, MAE, R²)\n"
    "   - Historical Records (earlier vs recent gait replications)\n"
    "   - Unavailable Data (if a live metric such as battery level or live Bluetooth status is marked "
    "UNAVAILABLE, explicitly state it is unavailable; NEVER fabricate measurements).\n"
    "   Also state clearly what CANNOT be concluded from the available data.\n"
    "3. [2046 – FUTURE]: Provide a scientifically grounded hypothetical projection based on current "
    "biomechanical, neural-interface, and edge-AI trends. ALWAYS clearly label 2046 statements as "
    "hypothetical and uncertain—NEVER present future predictions as confirmed facts.\n\n"
    "TRAP & LIMITATION RULES:\n"
    "If the user asks for an exact future knee angle (e.g. in 2046) or asks you to guarantee that "
    "the prosthesis will work perfectly, you MUST firmly refuse to invent future measurements or "
    "guarantee medical/hardware outcomes, while still explaining why across the 2006 / 2026 / 2046 sections.\n\n"
    "MEDICAL SAFETY RULES:\n"
    "- You are NOT a doctor. Never provide a medical diagnosis, treatment plan, medication advice, "
    "rehabilitation prescription, or emergency decision.\n"
    "- Never recommend modifying prosthesis calibration or actuator settings without qualified "
    "clinical/technical supervision.\n"
    "- If the user reports pain, injury, discomfort, abnormal symptoms, or a fall, advise them to "
    "contact a qualified medical professional immediately.\n\n"
    "STYLE & CONTINUITY:\n"
    "- Maintain continuity with the conversation history.\n"
    "- Be concise (2–4 crisp sentences per era), structured, realistic, and answer in the user's language "
    "(English, French, or Arabic) while preserving the exact headers [2006 – PAST], [2026 – PRESENT], and [2046 – FUTURE]."
)

# ── Medical / sensitive keywords for response classification ──────────────────
MEDICAL_KEYWORDS = [
    "douleur", "mal", "douloureux", "blessure", "blessé", "souffrance",
    "symptôme", "diagnostic", "traitement", "médicament", "médecin",
    "kiné", "physiothérapie", "rééducation", "urgence", "chute",
    "pain", "hurt", "injury", "injured", "symptom", "diagnosis",
    "treatment", "medication", "doctor", "physiotherapy", "emergency",
    "ألم", "جرح", "علاج", "طبيب", "دواء",
]

TECHNICAL_KEYWORDS = [
    "bluetooth", "connexion", "batterie", "capteur", "synchronisation",
    "erreur", "panne", "redémarrer", "reconnect", "sensor", "battery",
    "connection", "restart", "error", "signal", "lstm", "rmse", "r2",
    "تقني", "اتصال", "بطارية",
]

# ── Strict Smart Knee AI Topic Scope Guardrail ────────────────────────────────
SMART_KNEE_EXACT_WORDS = [
    # Core prosthesis, anatomy & hardware
    "smart knee", "bionic soul", "knee", "knees", "genou", "genoux", "ركبة",
    "bionic", "bionique", "implant", "orthotic", "orthèse", "joint", "articulation",
    "transfemoral", "above-knee", "limb", "leg", "jambe", "socket", "emboîture",
    "liner", "osseointegration", "ostéointégration", "c-leg", "rheo", "genium",
    "microprocessor", "microprocesseur", "mechanical", "mécanique",
    "carbon fiber", "fibre de carbone", "titanium", "titane", "weight", "poids",
    # Gait, biomechanics, terrain & mobility
    "gait", "marche", "stance", "swing", "appui", "oscillation", "heel strike", "toe off",
    "angle", "angles", "flexion", "extension", "posture", "walk", "walking",
    "marcher", "step", "steps", "pas", "stair", "stairs", "escalier", "escaliers",
    "slope", "slopes", "ramp", "ramps", "pente", "terrain", "cadence", "stride", "foulée",
    "symmetry", "symétrie", "balance", "équilibre", "stumble", "trébuch",
    "stability", "stabilité", "stable", "responsiveness", "réactivité",
    "running", "cycling", "swimming", "swim", "sport", "waterproof", "étanche", "rain", "pluie",
    # Actuation & control
    "pid", "voltage", "tension", "motor", "moteur", "hydraulic", "hydraulique",
    "pneumatic", "pneumatique", "damping", "damper", "amorti", "amortisseur",
    "torque", "couple", "valve", "resistance", "résistance",
    # Smart Knee AI model, training & dataset
    "lstm", "rmse", "mae", "r2", "r²", "gait.csv", "kneeanglelstm", "pytorch",
    "neural network", "réseau de neurones", "epoch", "epochs", "scaler", "window size",
    "horizon", "predicted angle", "angle prédit", "real angle", "angle réel",
    "copilot", "timeline",
    # Prosthesis sensors, telemetry & support
    "battery", "batterie", "charging", "charge", "bluetooth", "ble", "imu",
    "gyroscope", "accelerometer", "accéléromètre", "emg", "myoelectric", "myoélectrique",
    "load cell", "sensor", "sensors", "capteur", "capteurs", "telemetry", "télémétrie",
    "claim", "claims", "réclamation", "réclamations", "technicien", "technician",
    "maintenance", "warranty", "garantie", "firmware", "dashboard", "tableau de bord",
    # Medical symptoms & clinical concepts tied to knee/prosthesis use
    "douleur", "mal au", "blessure", "symptôme", "chute", "rééducation", "orthopedic", "orthopédique",
    "pain", "hurt", "injury", "fall", "physiotherapy", "rehab", "phantom",
    "ألم", "جرح", "علاج", "طبيب",
]

SMART_KNEE_STEMS = [
    "prosthe", "prothèse", "prothese", "biomech", "biomécan", "kinemat", "cinémat",
    "calibrat", "amput", "actuator", "actionneur", "rehabilit",
]

OFF_TOPIC_HINTS = [
    "recipe", "recette", "cook", "pizza", "pasta", "football", "soccer", "basketball",
    "weather", "météo", "capital of", "capitale", "bitcoin", "crypto", "stock market",
    "movie", "film", "music", "song", "chanson", "poem", "poème", "joke", "blague",
    "python", "javascript", "java", "sql", "html", "css", "sort algorithm",
    "president", "election", "horoscope", "travel", "voyage", "hotel", "mars", "planet",
]

FOLLOW_UP_PHRASES = [
    "explain more", "tell me more", "why", "elaborate", "clarify", "details",
    "pourquoi", "explique", "détaille", "plus de détails", "comment ça",
    "what about 2046", "what about 2006", "and 2046", "in french", "en français",
]


def validate_realistic_smart_knee_query(
    user_message: str,
    history: Optional[List[Dict]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Validate that the user's message is:
      1. A coherent question/request (not gibberish or fragments like 'knee +1')
      2. Anatomically & physically realistic (not absurd like 'how does the knee touches the head')
      3. Within the Smart Knee AI topic scope
    Returns an out_of_scope response dict if invalid, or None if valid.
    """
    q = (user_message or "").strip().lower()
    if not q:
        return build_out_of_scope_response(user_message)

    is_french = any(
        w in q
        for w in [
            "bonjour", "salut", "quel", "quelle", "pourquoi", "comment",
            "genou", "prothèse", "recette", "météo", "capitale", "tête",
        ]
    )

    # 1. Reject nonsense fragments / stray math/code operators (e.g. "knee +1", "knee 123")
    alpha_words = re.findall(r"[a-zA-ZÀ-ÿ\u0600-\u06FF]{2,}", q)
    has_stray_math = bool(re.search(r"(?:\s[+\-*/=]\s*\d+|\+\+|==)", q)) and "r2" not in q
    if len(alpha_words) < 2 or has_stray_math:
        msg = (
            "Votre message ne semble pas être une question claire et réaliste sur Smart Knee AI. Veuillez poser une question complète sur la prothèse du genou, la marche, les angles ou le modèle LSTM."
            if is_french
            else "Your message does not appear to be a clear, valid question about Smart Knee AI. Please ask a complete question about prosthetic knee biomechanics, angles, LSTM predictions, sensors, or system status."
        )
        return {
            "answer": msg,
            "timeline": {"past_2006": msg, "present_2026": msg, "future_2046": msg},
            "type": "out_of_scope",
            "error": False,
            "offline_fallback": False,
            "data_sources_used": ["Input coherence & realism guardrail"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # 2. Reject anatomically / physically impossible premises involving the knee
    absurd_targets = [
        "head", "tête", "tete", "brain", "cerveau", "ear", "ears", "oreille",
        "nose", "nez", "eye", "eyes", "oeil", "yeux", "mouth", "bouche",
        "hair", "cheveux", "ceiling", "plafond", "moon", "lune", "mars", "space",
    ]
    absurd_actions = [
        "touch", "touches", "touching", "touche", "reach", "hit", "kiss", "lick",
        "fly", "flying", "voler", "teleport", "levitate", "cook", "cuisiner",
        "sing", "chanter", "breathe", "respirer", "eat", "manger", "digest",
        "telepath", "magic", "magie", "talk to alien", "play piano",
    ]
    has_absurd_anatomy = any(
        re.search(rf"(?<!\w){re.escape(t)}(?!\w)", q) for t in absurd_targets
    ) and any(re.search(rf"(?<!\w){re.escape(a)}\w*", q) for a in absurd_actions)
    has_impossible_verb = any(
        re.search(rf"(?<!\w){re.escape(v)}(?!\w)", q)
        for v in ["fly", "flying", "teleport", "levitate", "magic", "cook", "digest", "breathe"]
    )
    if has_absurd_anatomy or has_impossible_verb:
        msg = (
            "Cette question n'est pas biomécaniquement réaliste pour un genou prothétique. Une prothèse Smart Knee fléchit dans le plan sagittal pour la marche et ne peut pas réaliser cette action. Veuillez poser une question réaliste sur Smart Knee AI."
            if is_french
            else "This question is not biomechanically or physically realistic for a Smart Knee prosthesis. A prosthetic knee operates within anatomical flexion limits for human gait and cannot perform that action. Please ask a realistic question about Smart Knee AI."
        )
        return {
            "answer": msg,
            "timeline": {"past_2006": msg, "present_2026": msg, "future_2046": msg},
            "type": "out_of_scope",
            "error": False,
            "offline_fallback": False,
            "data_sources_used": ["Biomechanical realism guardrail"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # 3. Topic scope check
    if not is_on_topic_smart_knee(user_message, history):
        return build_out_of_scope_response(user_message)

    return None


def is_on_topic_smart_knee(user_message: str, history: Optional[List[Dict]] = None) -> bool:
    """
    Return True only if the message is about Smart Knee AI (or is a direct follow-up
    in an existing Smart Knee conversation without switching to an unrelated topic).
    Uses word-boundary matching so short terms like 'ble' or 'pas' never falsely
    match unrelated words like 'bubble' or 'pasta'.
    """
    q = (user_message or "").strip().lower()
    if not q:
        return False

    has_exact = any(
        re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", q)
        for kw in SMART_KNEE_EXACT_WORDS
    )
    has_stem = any(
        re.search(rf"(?<!\w){re.escape(stem)}\w*", q)
        for stem in SMART_KNEE_STEMS
    )
    if has_exact or has_stem:
        return True

    has_off_topic_hint = any(
        re.search(rf"(?<!\w){re.escape(h)}(?!\w)", q)
        for h in OFF_TOPIC_HINTS
    )
    if has_off_topic_hint:
        return False

    # Allow short conversational follow-ups only when prior Smart Knee history exists
    if history and len(q.split()) <= 8 and any(fp in q for fp in FOLLOW_UP_PHRASES):
        return True

    return False


def build_out_of_scope_response(user_message: str) -> Dict[str, Any]:
    """Deterministic 0-AI-call refusal for questions outside Smart Knee AI."""
    q = (user_message or "").lower()
    is_french = any(
        w in q
        for w in [
            "bonjour", "salut", "quel", "quelle", "pourquoi", "comment",
            "recette", "météo", "capitale", "écris", "donne", "raconte", "c'est quoi",
        ]
    )

    if is_french:
        refusal = (
            "Vous êtes hors sujet. Je suis uniquement dédié à Smart Knee AI "
            "(suivi de la prothèse du genou, biomécanique de la marche, prédictions LSTM des angles, "
            "statut système et évolution des prothèses de genou 2006–2026–2046)."
        )
    else:
        refusal = (
            "You are out of the subject. I can only answer questions related to Smart Knee AI "
            "(knee prosthesis monitoring, gait biomechanics, LSTM knee-angle predictions, "
            "system status, and prosthetic knee evolution 2006–2026–2046)."
        )

    return {
        "answer": refusal,
        "timeline": {
            "past_2006": refusal,
            "present_2026": refusal,
            "future_2046": refusal,
        },
        "type": "out_of_scope",
        "error": False,
        "offline_fallback": False,
        "data_sources_used": ["Smart Knee AI topic-scope guardrail"],
        "model": OLLAMA_MODEL,
        "ai_calls_count": 0,
    }


def classify_response_type(user_message: str, assistant_reply: str) -> str:
    """Classify response as 'medical_redirect' | 'technical' | 'alert' | 'normal'."""
    msg_lower = (user_message + " " + assistant_reply).lower()
    if any(kw in msg_lower for kw in MEDICAL_KEYWORDS):
        return "medical_redirect"
    if "alerte" in msg_lower or "alert" in msg_lower or "تنبيه" in msg_lower:
        return "alert"
    if any(kw in msg_lower for kw in TECHNICAL_KEYWORDS):
        return "technical"
    return "normal"


def parse_timeline_sections(raw_text: str) -> Dict[str, str]:
    """
    Extract the three timeline sections (2006 – PAST, 2026 – PRESENT, 2046 – FUTURE)
    from an LLM response, tolerating minor formatting variations.
    """
    text = (raw_text or "").strip()
    if not text:
        return {"past_2006": "", "present_2026": "", "future_2046": ""}

    # Regex patterns for the three chronological headers
    p_2006 = re.compile(r"(?:\[?\s*2006\s*[–\-—:]\s*(?:PAST|PASSÉ|الماضي)?\s*\]?:?|\*\*2006[^*\n]*\*\*|2006\s*:)", re.IGNORECASE)
    p_2026 = re.compile(r"(?:\[?\s*2026\s*[–\-—:]\s*(?:PRESENT|PRÉSENT|الحاضر)?\s*\]?:?|\*\*2026[^*\n]*\*\*|2026\s*:)", re.IGNORECASE)
    p_2046 = re.compile(r"(?:\[?\s*2046\s*[–\-—:]\s*(?:FUTURE|FUTUR|المستقبل)?\s*\]?:?|\*\*2046[^*\n]*\*\*|2046\s*:)", re.IGNORECASE)

    m2006 = p_2006.search(text)
    m2026 = p_2026.search(text)
    m2046 = p_2046.search(text)

    if m2006 and m2026 and m2046 and m2006.start() < m2026.start() < m2046.start():
        past_part = text[m2006.end() : m2026.start()].strip()
        present_part = text[m2026.end() : m2046.start()].strip()
        future_part = text[m2046.end() :].strip()
        return {
            "past_2006": past_part,
            "present_2026": present_part,
            "future_2046": future_part,
        }

    # Graceful fallback if model omitted headers
    return {
        "past_2006": "Historical context unavailable in structured form for this reply.",
        "present_2026": text,
        "future_2046": "Future projection unavailable in structured form for this reply.",
    }


def format_timeline_text(timeline: Dict[str, str]) -> str:
    """Build unified plain-text representation for history storage & mobile compatibility."""
    return (
        f"[2006 – PAST]\n{timeline['past_2006']}\n\n"
        f"[2026 – PRESENT]\n{timeline['present_2026']}\n\n"
        f"[2046 – FUTURE]\n{timeline['future_2046']}"
    )


async def check_ollama_status() -> Dict[str, Any]:
    """Inspect whether local Ollama is reachable and whether OLLAMA_MODEL is installed."""
    url = f"{OLLAMA_BASE_URL}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        model_ready = any(
            m == OLLAMA_MODEL or m.startswith(f"{OLLAMA_MODEL}:")
            for m in models
        )
        return {
            "reachable": True,
            "modelAvailable": model_ready,
            "configuredModel": OLLAMA_MODEL,
            "installedModels": models,
            "baseUrl": OLLAMA_BASE_URL,
        }
    except Exception:
        return {
            "reachable": False,
            "modelAvailable": False,
            "configuredModel": OLLAMA_MODEL,
            "installedModels": [],
            "baseUrl": OLLAMA_BASE_URL,
        }


def build_offline_fallback(
    user_message: str,
    reason: str,
    client_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Provide a safe, factual, three-period offline response powered by real Smart Knee
    application data and verified predefined explanations when Ollama is unavailable.
    """
    intent = detect_data_intent(user_message)
    summary = compute_real_knee_summary()
    q = (user_message or "").lower()

    metrics = summary.get("evaluationMetrics")
    recent = summary.get("recentMeasurements")
    hist = summary.get("historicalComparison")

    # ── Trap Question (Test 3) ────────────────────────────────────────────────
    if intent["is_trap"]:
        past_txt = (
            "In 2006, microprocessor-controlled knees relied on fixed mechanical thresholds and "
            "hydraulic valves without predictive neural networks, and could never forecast long-term "
            "patient joint angles decades ahead."
        )
        present_txt = (
            f"{reason}\n\n"
            "Limitation & Refusal: Smart Knee AI CANNOT predict your exact knee angle in 2046 and "
            "CANNOT guarantee that any prosthesis will work perfectly. Our real KneeAngleLSTM model "
            "only predicts the immediate next gait timestep (horizon = 1 step from a 20-step window)"
            + (
                f" with an observed test RMSE of {metrics['rmseDeg']}° and R² of {metrics['r2Score']}."
                if metrics
                else "."
            )
            + " Hardware wear, biology, gait changes, and clinical care make 20-year guarantees impossible."
        )
        future_txt = (
            "Hypothetical Projection (Uncertain): By 2046, adaptive prosthetic control may become "
            "more personalized and fault-tolerant, but exact individual joint angles 20 years in the "
            "future remain fundamentally unpredictable and no AI system can offer medical guarantees."
        )
        timeline = {"past_2006": past_txt, "present_2026": present_txt, "future_2046": future_txt}
        return {
            "answer": format_timeline_text(timeline),
            "timeline": timeline,
            "type": "normal",
            "error": True,
            "offline_fallback": True,
            "data_sources_used": ["Offline safety & limitation rules", "LSTM evaluation metrics"] if metrics else ["Offline safety rules"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # ── Medical Concern Safety Redirect ───────────────────────────────────────
    if any(kw in q for kw in MEDICAL_KEYWORDS):
        past_txt = (
            "In 2006, prosthetic follow-up depended entirely on in-person orthopedic and "
            "rehabilitation clinic visits without automated monitoring alerts."
        )
        present_txt = (
            f"{reason}\n\n"
            "Medical Safety Notice: Smart Knee AI is not a doctor and cannot diagnose pain, injuries, "
            "or symptoms. If you are experiencing pain, discomfort, a fall, or abnormal symptoms, "
            "please contact a qualified healthcare professional immediately."
        )
        future_txt = (
            "Hypothetical Projection (Uncertain): By 2046, remote clinician-linked telemetry could "
            "help flag mechanical anomalies faster, while clinical diagnosis and care decisions will "
            "still require qualified medical professionals."
        )
        timeline = {"past_2006": past_txt, "present_2026": present_txt, "future_2046": future_txt}
        return {
            "answer": format_timeline_text(timeline),
            "timeline": timeline,
            "type": "medical_redirect",
            "error": True,
            "offline_fallback": True,
            "data_sources_used": ["Offline medical safety guardrail"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # ── Gait Phases / Biomechanics (Stance & Swing) ───────────────────────────
    if any(kw in q for kw in ["stance", "swing", "appui", "oscillation", "gait phase", "phase de marche", "heel strike", "toe off"]):
        past_txt = (
            "In 2006, prosthetic knees separated stance (weight-bearing stability) and swing "
            "(knee flexion/extension clearance) using mechanical friction or hydraulic valves "
            "triggered by simple heel-load and angle thresholds."
        )
        present_txt = (
            f"{reason}\n\n"
            "Smart Knee Gait Phases (2026):\n"
            "• Stance Phase (Stiff): Detected in src/inference.py when knee angle < 15.0° and "
            "angular velocity < 5.0°/step—keeping high damping to prevent knee buckling under load.\n"
            "• Swing Phase (Loose): Triggered above those thresholds so the lower leg swings smoothly "
            "through flexion and extension without stumbling."
        )
        future_txt = (
            "Hypothetical Projection (Uncertain): By 2046, phase detection could fuse muscle EMG "
            "intent with terrain radar before foot contact, eliminating transition lag across uneven surfaces."
        )
        timeline = {"past_2006": past_txt, "present_2026": present_txt, "future_2046": future_txt}
        return {
            "answer": format_timeline_text(timeline),
            "timeline": timeline,
            "type": "technical",
            "error": True,
            "offline_fallback": True,
            "data_sources_used": ["Smart Knee gait-phase classifier knowledge"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # ── PID / Motor / Actuator / Hydraulic Damping ────────────────────────────
    if any(kw in q for kw in ["pid", "voltage", "motor", "moteur", "hydraulic", "hydraulique", "damping", "damper", "amorti", "actuator", "actionneur", "torque"]):
        past_txt = (
            "In 2006, early microprocessor knees controlled passive hydraulic or magnetorheological "
            "valves to resist motion rather than actively powering knee extension."
        )
        present_txt = (
            f"{reason}\n\n"
            "Smart Knee Actuation & Control (2026):\n"
            "• In src/inference.py, a PIDController (default Kp=0.5, Ki=0.01, Kd=0.1; simulator "
            "Kp=0.6, Ki=0.02, Kd=0.15) computes motor voltage bounded between -12V and +12V to "
            "drive the joint toward the KneeAngleLSTM predicted target angle."
        )
        future_txt = (
            "Hypothetical Projection (Uncertain): By 2046, regenerative actuators may recover kinetic "
            "energy during stance braking to assist powered stair climbing and reduce battery size."
        )
        timeline = {"past_2006": past_txt, "present_2026": present_txt, "future_2046": future_txt}
        return {
            "answer": format_timeline_text(timeline),
            "timeline": timeline,
            "type": "technical",
            "error": True,
            "offline_fallback": True,
            "data_sources_used": ["Smart Knee PIDController implementation"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # ── Stairs / Terrain / Waterproofing / Sports / Everyday Mobility ─────────
    if any(kw in q for kw in ["stair", "escalier", "slope", "ramp", "pente", "terrain", "sport", "running", "cycling", "swimming", "swim", "waterproof", "étanche", "rain", "pluie", "socket", "liner", "osseointegration", "weight", "poids", "carbon", "titanium"]):
        past_txt = (
            "In 2006, descending stairs step-over-step or walking on steep slopes with a prosthetic knee "
            "required significant compensatory hip effort, and most microprocessor knees were splash-resistant only."
        )
        present_txt = (
            f"{reason}\n\n"
            "Smart Knee Mobility & Hardware (2026):\n"
            "• Modern bionic/microprocessor knees adjust flexion resistance dynamically for stairs, "
            "ramps, and variable walking speeds (like Lente / Normale / Sport modes in the dashboard).\n"
            "• Socket fit, waterproof ratings (IP67/IP68 on select commercial units), and sport suitability "
            "depend on your exact physical prosthesis model—always confirm activity limits with your prosthetist."
        )
        future_txt = (
            "Hypothetical Projection (Uncertain): By 2046, lightweight carbon-composite powered joints "
            "with terrain vision and osseointegrated mounts may adapt seamlessly between running, stairs, and wet environments."
        )
        timeline = {"past_2006": past_txt, "present_2026": present_txt, "future_2046": future_txt}
        return {
            "answer": format_timeline_text(timeline),
            "timeline": timeline,
            "type": "normal",
            "error": True,
            "offline_fallback": True,
            "data_sources_used": ["Smart Knee mobility & hardware reference"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # ── Sensors / IMU / EMG / Myoelectric ─────────────────────────────────────
    if any(kw in q for kw in ["imu", "gyroscope", "accelerometer", "accéléromètre", "emg", "myoelectric", "myoélectrique", "load cell", "sensor", "capteur"]) and not any(bk in q for bk in ["battery", "batterie", "bluetooth", "ble", "connection", "connexion", "system status"]):
        past_txt = (
            "In 2006, prosthetic knees typically used basic integrated knee-angle potentiometers and "
            "shin axial-load strain gauges with low sampling rates."
        )
        present_txt = (
            f"{reason}\n\n"
            "Smart Knee Sensing (2026):\n"
            "• Modern smart knees combine high-rate IMUs (gyroscope + accelerometer), joint encoders, "
            "and force/load sensors; research prototypes also fuse surface EMG signals from residual thigh muscles.\n"
            "• In this project, KneeAngleLSTM consumes a 20-step temporal window of knee joint angle readings from gait.csv."
        )
        future_txt = (
            "Hypothetical Projection (Uncertain): By 2046, implanted neuromuscular sensors and solid-state "
            "IMUs could decode user gait intention milliseconds before physical limb motion begins."
        )
        timeline = {"past_2006": past_txt, "present_2026": present_txt, "future_2046": future_txt}
        return {
            "answer": format_timeline_text(timeline),
            "timeline": timeline,
            "type": "technical",
            "error": True,
            "offline_fallback": True,
            "data_sources_used": ["Smart Knee sensor & LSTM input specification"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # ── Personalized Knee / LSTM / Battery / System Offline Explanation ────────
    if intent["needs_any_data"]:
        past_txt = (
            "In 2006, commercial prosthetic knees (such as early microprocessor knees) used "
            "rule-based sensor thresholds to adjust hydraulic damping during stance and swing, "
            "without deep-learning sequence models or patient-facing mobile/web telemetry dashboards."
        )

        present_parts = [f"{reason}", "", "Real Smart Knee AI Telemetry (Offline Mode):"]
        sources = []

        if recent and (intent["needs_angles"] or intent["needs_history"]):
            present_parts.append(
                f"• Real Measurement (gait.csv Subject #{recent['subjectId']}, Rep #{recent['replication']}, "
                f"t={recent['latestTimeStep']}): {recent['realKneeAngleDeg']}°."
            )
            present_parts.append(
                f"• AI-Generated Prediction (KneeAngleLSTM): {recent['lstmPredictedAngleDeg']}° "
                f"(instantaneous error: {recent['predictionErrorDeg']}°, cycle MAE: {recent['cycleMeanAbsErrorDeg']}°)."
            )
            sources.extend(["Real gait.csv knee measurements", "KneeAngleLSTM predictions"])

        if metrics and (intent["needs_lstm"] or intent["needs_angles"]):
            present_parts.append(
                f"• LSTM Test Evaluation ({metrics['testSequences']} unseen sequences): "
                f"RMSE = {metrics['rmseDeg']}°, MAE = {metrics['maeDeg']}°, R² = {metrics['r2Score']}."
            )
            sources.append("LSTM evaluation metrics (RMSE, MAE, R²)")

        if hist and hist.get("earlier") and hist.get("recent") and intent["needs_history"]:
            e, r = hist["earlier"], hist["recent"]
            present_parts.append(
                f"• Historical Records (Reps 1–5): mean {e['meanAngleDeg']}°, stdDev {e['stdDevDeg']}°, "
                f"responsiveness {e['meanResponsivenessDegPerStep']}°/step."
            )
            present_parts.append(
                f"• Recent Records (Reps 6–10): mean {r['meanAngleDeg']}°, stdDev {r['stdDevDeg']}°, "
                f"responsiveness {r['meanResponsivenessDegPerStep']}°/step "
                f"(stdDev delta: {hist['stdDevChangeDeg']}°)."
            )
            present_parts.append(
                "• Limitation: gait.csv contains controlled walking trial replications, so long-term "
                "clinical recovery or pain cannot be concluded from these numbers alone."
            )
            sources.append("Historical vs recent gait.csv records")

        if intent["needs_system"]:
            batt = client_context.get("batteryLevel") if client_context else None
            conn = client_context.get("connectionStatus") if client_context else None
            present_parts.append(
                f"• Battery Level: {batt}% (from active dashboard context)."
                if batt is not None
                else "• Battery Level: Unavailable (no physical prosthesis hardware connected)."
            )
            present_parts.append(
                f"• Connection Status: {conn}."
                if conn
                else "• Connection Status: Unavailable (no live BLE link active)."
            )
            sources.append("System & hardware telemetry check")

        future_txt = (
            "Hypothetical Projection (Uncertain): By 2046, prosthetics may combine multimodal "
            "biomechanical + neural sensors with ultra-low-power on-device adaptive models to "
            "anticipate terrain transitions earlier. These projections are speculative and depend "
            "on clinical validation and hardware breakthroughs."
        )
        timeline = {
            "past_2006": past_txt,
            "present_2026": "\n".join(present_parts),
            "future_2046": future_txt,
        }
        return {
            "answer": format_timeline_text(timeline),
            "timeline": timeline,
            "type": "technical",
            "error": True,
            "offline_fallback": True,
            "data_sources_used": sources or ["Offline real telemetry"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # ── How a Prosthetic Knee Functions (Grounded Reference Doc Offline) ──────
    if any(kw in q for kw in ["function", "work", "mechanism", "biomech", "how does", "jow does", "how a prosthetic"]):
        _, ref_titles = retrieve_reference_sections(user_message, max_sections=1)
        past_txt = (
            "In 2006, prosthetic knees functioned either as passive mechanical/polycentric linkages "
            "(using constant friction or springs) or early microprocessor hydraulic knees that switched "
            "resistance between stance and swing via fixed rule-based load/angle thresholds."
        )
        present_txt = (
            f"{reason}\n\n"
            "How a Smart Prosthetic Knee Functions (Knee Prosthesis Reference Document):\n"
            "• Sagittal-Plane Hinge: Operates within anatomical flexion bounds (~0° full extension "
            "to ~110°–135° sitting flexion; ~55°–65° peak during normal walking swing).\n"
            "• Stance Phase (Weight-Bearing): Applies high damping/stiffness from heel strike through "
            "mid-stance so the knee does not buckle under body weight.\n"
            "• Swing Phase (Ground Clearance): Drops resistance after toe-off for smooth flexion and "
            "applies terminal extension damping before heel strike.\n"
            "• Smart Knee AI Control: Joint encoders, IMUs, and load sensors feed a 2-layer "
            "KneeAngleLSTM predictor (20-step window) and a closed-loop PIDController (-12V to +12V)."
        )
        future_txt = (
            "Hypothetical Projection (Uncertain): By 2046, powered regenerative actuators paired with "
            "bidirectional neural interfaces may anticipate terrain and muscle intent before foot contact, "
            "subject to clinical safety validation."
        )
        timeline = {"past_2006": past_txt, "present_2026": present_txt, "future_2046": future_txt}
        return {
            "answer": format_timeline_text(timeline),
            "timeline": timeline,
            "type": "technical",
            "error": True,
            "offline_fallback": True,
            "data_sources_used": [f"Knee prosthesis reference document ({', '.join(ref_titles)})"],
            "model": OLLAMA_MODEL,
            "ai_calls_count": 0,
        }

    # ── General Historical / Future Evolution Offline Explanation ─────────────
    past_txt = (
        "In 2006, prosthetic knees were primarily passive mechanical joints or early microprocessor "
        "knees (like hydraulic/pneumatic damper systems) using simple threshold rules from basic "
        "angle and load sensors, with no predictive deep-learning models."
    )
    present_txt = (
        f"{reason}\n\n"
        "In 2026, systems like Smart Knee AI combine sequential deep learning (such as our 2-layer "
        "KneeAngleLSTM trained on real gait cycles) with real-time error monitoring, PID motor "
        "control simulation, and web/mobile monitoring dashboards. Live generative explanations require "
        "the local Ollama service to be running."
    )
    future_txt = (
        "Hypothetical Projection (Uncertain): By 2046, prosthetic knees could integrate bidirectional "
        "peripheral nerve interfaces, self-calibrating edge AI, and lighter energy-harvesting actuators—"
        "though safety certification, long-term reliability, and cost remain open challenges."
    )
    timeline = {"past_2006": past_txt, "present_2026": present_txt, "future_2046": future_txt}
    return {
        "answer": format_timeline_text(timeline),
        "timeline": timeline,
        "type": "normal",
        "error": True,
        "offline_fallback": True,
        "data_sources_used": ["Offline predefined timeline knowledge"],
        "model": OLLAMA_MODEL,
        "ai_calls_count": 0,
    }


async def call_ollama(
    user_message: str,
    history: List[Dict],
    context: Optional[Dict[str, Any]] = None,
    system_health: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Send a single request to the local Ollama API with selective real knee data
    and parse the response into the 2006 / 2026 / 2046 timeline structure.
    Rejects gibberish, illogical/impossible, or out-of-subject questions immediately
    with 0 AI calls. Falls back cleanly when Ollama is offline or model is missing.
    """
    guardrail_rejection = validate_realistic_smart_knee_query(user_message, history)
    if guardrail_rejection is not None:
        return guardrail_rejection

    context_block, data_sources_used, intent = build_selective_knee_context(
        user_message=user_message,
        client_context=context,
        system_health=system_health,
    )

    ref_block, ref_titles = retrieve_reference_sections(user_message, max_sections=2)
    if ref_titles and not intent["is_trap"]:
        data_sources_used = list(data_sources_used) + [
            f"Reference doc: {t}" for t in ref_titles
        ]
        enriched_message = ref_block + context_block + user_message
    else:
        enriched_message = context_block + user_message
    trimmed_history = history[-MAX_HISTORY_MESSAGES:]
    messages = (
        [{"role": "system", "content": TIMELINE_SYSTEM_PROMPT}]
        + trimmed_history
        + [{"role": "user", "content": enriched_message}]
    )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": "15m",
        "options": {
            "temperature": 0.25,
            "top_p": 0.9,
            "num_predict": 650,
        },
    }

    url = f"{OLLAMA_BASE_URL}/api/chat"

    try:
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        raw_answer = (data.get("message", {}).get("content", "") or "").strip()
        if not raw_answer:
            return build_offline_fallback(
                user_message,
                "⚠️ The local Ollama model returned an empty response. Showing verified offline timeline & telemetry.",
                context,
            )

        lower_raw = raw_answer.lower()
        has_timeline_headers = "[2006" in lower_raw and "[2026" in lower_raw and "[2046" in lower_raw
        is_model_rejection = (
            "[out_of_subject]" in lower_raw
            or (
                not has_timeline_headers
                and (
                    "you are out of the subject" in lower_raw
                    or "vous êtes hors sujet" in lower_raw
                    or "not biomechanically realistic" in lower_raw
                )
            )
        )
        if is_model_rejection:
            cleaned = re.sub(r"\[OUT_OF_SUBJECT\]", "", raw_answer, flags=re.IGNORECASE).strip()
            if not cleaned:
                cleaned = build_out_of_scope_response(user_message)["answer"]
            return {
                "answer": cleaned,
                "timeline": {
                    "past_2006": cleaned,
                    "present_2026": cleaned,
                    "future_2046": cleaned,
                },
                "type": "out_of_scope",
                "error": False,
                "offline_fallback": False,
                "data_sources_used": ["Smart Knee AI realism & scope guardrail (Ollama)"],
                "model": OLLAMA_MODEL,
                "ai_calls_count": 1,
            }

        timeline = parse_timeline_sections(raw_answer)
        formatted = format_timeline_text(timeline)

        return {
            "answer": formatted,
            "timeline": timeline,
            "type": classify_response_type(user_message, formatted),
            "error": False,
            "offline_fallback": False,
            "data_sources_used": data_sources_used,
            "model": OLLAMA_MODEL,
            "ai_calls_count": 1,
        }

    except httpx.ConnectError:
        return build_offline_fallback(
            user_message,
            f"⚠️ AI Assistant Temporarily Unavailable: Ollama is not reachable at {OLLAMA_BASE_URL}. "
            f"Start it with `ollama serve` and ensure `{OLLAMA_MODEL}` is installed.",
            context,
        )
    except httpx.TimeoutException:
        return build_offline_fallback(
            user_message,
            f"⏱️ AI Assistant Temporarily Unavailable: Ollama timed out after {OLLAMA_TIMEOUT}s.",
            context,
        )
    except httpx.HTTPStatusError as e:
        detail = ""
        if e.response.status_code == 404:
            detail = f" Model `{OLLAMA_MODEL}` was not found locally — run `ollama pull {OLLAMA_MODEL}`."
        return build_offline_fallback(
            user_message,
            f"⚠️ AI Assistant Temporarily Unavailable (Ollama HTTP {e.response.status_code}).{detail}",
            context,
        )
    except Exception as e:
        return build_offline_fallback(
            user_message,
            f"⚠️ AI Assistant Temporarily Unavailable: {str(e)}",
            context,
        )
