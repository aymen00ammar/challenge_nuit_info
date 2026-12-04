"""
chatbot_server.py
-----------------
Smart Knee AI — FastAPI Backend

Endpoints:
  Auth:
    POST /login

  Claims:
    GET    /claims
    POST   /claims
    PUT    /claims/{claim_id}

  Chatbot (Ollama/llama3.1 — local, no cloud):
    POST   /api/chatbot/message
    GET    /api/chatbot/history
    DELETE /api/chatbot/history
"""

import os
import jwt
from datetime import datetime, timedelta, timezone
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# ── Local service modules ─────────────────────────────────────────────────────
from services.ollama_service import (
    call_ollama,
    check_ollama_status,
    OLLAMA_MODEL,
    MAX_HISTORY_MESSAGES,
)
from services.knee_data_service import compute_real_knee_summary
from services import chatbot_service

load_dotenv()

# ── JWT Configuration ─────────────────────────────────────────────────────────
SECRET_KEY = "super_secret_key_bionic"
ALGORITHM  = "HS256"

# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(title="Smart Knee AI API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory Claims DB ───────────────────────────────────────────────────────
claims_db: List[Dict[str, Any]] = []
next_claim_id = 1

# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Models
# ─────────────────────────────────────────────────────────────────────────────

class Claim(BaseModel):
    id: int
    userName: str
    prosthesisId: str
    reclamation: str
    status: str

class CreateClaim(BaseModel):
    userName: str
    prosthesisId: str
    reclamation: str

class UpdateClaimStatus(BaseModel):
    status: str

class LoginRequest(BaseModel):
    username: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    role: str

class ChatContext(BaseModel):
    """Optional prosthesis context sent from the dashboard."""
    batteryLevel: Optional[float]     = None
    connectionStatus: Optional[str]   = None
    kneeAngle: Optional[float]        = None
    predictedAngle: Optional[float]   = None
    sensorStatus: Optional[str]       = None
    lastAlert: Optional[str]          = None
    currentScreen: Optional[str]      = None

class ChatRequest(BaseModel):
    message: str
    context: Optional[ChatContext] = None

class ChatResponse(BaseModel):
    answer: str
    response: str      # added for mobile compatibility
    type: str          # normal | technical | alert | medical_redirect | out_of_scope
    createdAt: str
    timeline: Optional[Dict[str, str]] = None
    dataSourcesUsed: List[str] = []
    offlineFallback: bool = False
    modelUsed: str = OLLAMA_MODEL
    aiCallsCount: int = 1


# ─────────────────────────────────────────────────────────────────────────────
# Auth Helper
# ─────────────────────────────────────────────────────────────────────────────

def extract_username(authorization: Optional[str]) -> str:
    """
    Decode the JWT from the Authorization header and return the username (sub).
    Fallback to "mobile_user" if token is missing or invalid (for mobile app compatibility).
    """
    if not authorization or not authorization.startswith("Bearer "):
        return "mobile_user"
    token = authorization.split(" ", 1)[1]
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if not username:
            return "mobile_user"
        return username
    except jwt.PyJWTError:
        return "mobile_user"


# ─────────────────────────────────────────────────────────────────────────────
# Authentication Endpoints (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/login", response_model=TokenResponse)
async def login(req: LoginRequest):
    """Authenticate user and return a JWT token."""
    if req.username == "admin" and req.password == "admin123":
        role = "admin"
    elif req.username == "tech" and req.password == "tech123":
        role = "technician"
    else:
        raise HTTPException(status_code=401, detail="Identifiants incorrects")

    expiration = datetime.now(timezone.utc) + timedelta(hours=2)
    token_data = {"sub": req.username, "role": role, "exp": expiration}
    token = jwt.encode(token_data, SECRET_KEY, algorithm=ALGORITHM)

    return {"access_token": token, "role": role}


# ─────────────────────────────────────────────────────────────────────────────
# Claims Endpoints (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/claims", response_model=List[Claim])
async def get_claims():
    return claims_db

@app.post("/claims", response_model=Claim)
async def create_claim(claim: CreateClaim):
    global next_claim_id
    new_claim = {
        "id": next_claim_id,
        "userName": claim.userName,
        "prosthesisId": claim.prosthesisId,
        "reclamation": claim.reclamation,
        "status": "non traité"
    }
    claims_db.append(new_claim)
    next_claim_id += 1
    return new_claim

@app.put("/claims/{claim_id}", response_model=Claim)
async def update_claim_status(claim_id: int, status_update: UpdateClaimStatus):
    for claim in claims_db:
        if claim["id"] == claim_id:
            claim["status"] = status_update.status
            return claim
    raise HTTPException(status_code=404, detail="Réclamation introuvable")


# ─────────────────────────────────────────────────────────────────────────────
# Chatbot Endpoints — Ollama / llama3.1 (local, no cloud)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
@app.post("/api/chatbot/message", response_model=ChatResponse)
async def chatbot_message(
    request: ChatRequest,
    authorization: Optional[str] = Header(None)
):
    """
    Send a user message to the Timeline AI Copilot (local Ollama + real knee data).
    Validates input before making at most 1 AI call and falls back cleanly if offline.
    """
    clean_message = (request.message or "").strip()
    if not clean_message:
        raise HTTPException(
            status_code=400,
            detail="Veuillez saisir une question valide (le message ne peut pas être vide)."
        )
    if len(clean_message) > 2000:
        raise HTTPException(
            status_code=400,
            detail="Le message est trop long (maximum 2000 caractères)."
        )

    username = extract_username(authorization)

    # Retrieve conversation history for this user (Ollama-compatible format)
    history = chatbot_service.get_ollama_history(username)

    # Convert optional ChatContext model to plain dict
    context_dict = request.context.model_dump() if request.context else None

    # Non-PII system health summary
    system_health = {
        "apiStatus": "online",
        "claimsCount": len(claims_db),
    }

    # Call the local Ollama model (with selective real knee data & offline fallback)
    result = await call_ollama(
        user_message=clean_message,
        history=history,
        context=context_dict,
        system_health=system_health,
    )

    now = datetime.now(timezone.utc).isoformat()

    # Store the user message (tag out-of-scope prompts so they don't pollute LLM history)
    user_msg_type = "out_of_scope_user" if result["type"] == "out_of_scope" else "normal"
    chatbot_service.add_message(
        username=username,
        role="user",
        content=clean_message,
        message_type=user_msg_type
    )

    # Store the assistant reply
    chatbot_service.add_message(
        username=username,
        role="assistant",
        content=result["answer"],
        message_type=result["type"],
        timeline=result.get("timeline"),
        data_sources_used=result.get("data_sources_used"),
        offline_fallback=result.get("offline_fallback", False),
    )

    return ChatResponse(
        answer=result["answer"],
        response=result["answer"],  # mobile compatibility
        type=result["type"],
        createdAt=now,
        timeline=result.get("timeline"),
        dataSourcesUsed=result.get("data_sources_used", []),
        offlineFallback=result.get("offline_fallback", False),
        modelUsed=result.get("model", OLLAMA_MODEL),
        aiCallsCount=result.get("ai_calls_count", 0),
    )


@app.get("/api/copilot/knee-summary")
async def copilot_knee_summary():
    """Return real knee dataset & LSTM metrics plus live Ollama status (no PII)."""
    summary = compute_real_knee_summary()
    ollama_status = await check_ollama_status()
    return {
        **summary,
        "ollamaStatus": ollama_status,
        "systemStatus": {
            "backendApi": "online",
            "claimsCount": len(claims_db),
            "liveProsthesisConnected": False,
            "batteryLevel": None,
        },
    }


@app.get("/api/copilot/transparency")
async def copilot_transparency():
    """Return real, accurate transparency metadata reflecting the live implementation."""
    ollama_status = await check_ollama_status()
    summary = compute_real_knee_summary()
    return {
        "title": "HOW DOES OUR AI COPILOT WORK?",
        "provider": "Ollama (100% Local Inference — No Cloud LLM)",
        "configuredModel": OLLAMA_MODEL,
        "ollamaStatus": ollama_status,
        "aiCallsPerInteraction": {
            "normal": 1,
            "invalidOrOffline": 0,
            "description": (
                "Each valid user question triggers at most 1 call to the local Ollama /api/chat "
                "endpoint (non-streaming). Invalid requests and offline fallbacks make 0 AI calls."
            ),
        },
        "timelineApproach": [
            {
                "era": "2006 – PAST",
                "color": "blue",
                "purpose": "Historical baseline grounded in documented prosthetic and biomechanical engineering circa 2006.",
            },
            {
                "era": "2026 – PRESENT",
                "color": "cyan",
                "purpose": "Current state combining modern biomechanics with actual Smart Knee AI measurements, LSTM predictions, and explicit reporting of missing hardware telemetry.",
            },
            {
                "era": "2046 – FUTURE",
                "color": "purple",
                "purpose": "Scientifically grounded hypothetical projection—always explicitly flagged as uncertain and never presented as confirmed fact.",
            },
        ],
        "kneeDataAccess": {
            "strategy": "Selective intent-based retrieval (never sends the full database or raw CSV to the LLM).",
            "sources": [
                "data/knee_prosthesis_reference.md (grounded prosthetic knee engineering & biomechanics reference document)",
                "data/raw/gait.csv (60,600 knee joint angle records across 10 subjects, filtered & summarized on demand)",
                "models/best_lstm_model.pth + data/processed/scaler.pkl (real KneeAngleLSTM inference & test evaluation: RMSE, MAE, R²)",
                "Optional live dashboard telemetry context (batteryLevel, connectionStatus, kneeAngle, predictedAngle) when available",
            ],
            "modelArchitecture": summary.get("modelArchitecture"),
            "evaluationMetrics": summary.get("evaluationMetrics"),
        },
        "informationSentToModel": [
            "Dedicated Timeline Copilot system prompt with medical & anti-hallucination guardrails",
            f"Up to {MAX_HISTORY_MESSAGES} most recent conversation turns (user + assistant) for continuity",
            "Only the compact numerical telemetry/summary slice relevant to the detected question intent",
            "The user's validated message (max 2000 characters)",
        ],
        "dataPrivacy": [
            "All LLM inference runs locally via Ollama—no user messages or knee measurements are sent to external cloud APIs.",
            "No sensitive credentials (JWT secret) or private patient claim names are forwarded to Ollama.",
            "Conversation history is stored in memory per authenticated username (with automatic 100-message cap) and can be cleared anytime.",
        ],
        "limitations": [
            "data/raw/gait.csv contains recorded gait-lab walking trials (subjects 1–10), not continuous multi-month clinical hospital records.",
            "Live physical prosthesis telemetry (such as real-time Bluetooth battery % or live IMU stream) is marked Unavailable when no physical device is connected.",
            "KneeAngleLSTM predicts 1 timestep ahead from a 20-step window; it cannot predict angles years into the future (e.g., 2046).",
            "If Ollama is offline or the configured model is not pulled, the system switches to a verified deterministic fallback using real dataset metrics.",
        ],
        "medicalSafetyRestrictions": [
            "Not a medical device or physician: never provides diagnoses, prescriptions, medication advice, or rehabilitation plans.",
            "Never recommends altering prosthesis calibration or actuator settings without qualified clinical or technical supervision.",
            "Automatically flags pain, injury, discomfort, or fall reports and directs the user to contact a qualified healthcare professional.",
            "Refuses trap prompts requesting exact future measurements in 2046 or performance guarantees.",
            "Strict Smart Knee AI topic-scope guardrail: questions unrelated to Smart Knee AI are rejected with 0 AI calls ('You are out of the subject').",
        ],
    }


@app.get("/api/chatbot/history")
async def chatbot_history(authorization: Optional[str] = Header(None)):
    """Return the full conversation history for the authenticated user."""
    username = extract_username(authorization)
    return {
        "username": username,
        "history": chatbot_service.get_history(username)
    }


@app.delete("/api/chatbot/history")
async def chatbot_clear_history(authorization: Optional[str] = Header(None)):
    """Clear all chat history for the authenticated user."""
    username = extract_username(authorization)
    chatbot_service.clear_history(username)
    return {"message": "Historique supprimé avec succès.", "username": username}


# ─────────────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "service": "Smart Knee AI API", "version": "2.0.0"}


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("chatbot_server:app", host="0.0.0.0", port=8000, reload=True)

