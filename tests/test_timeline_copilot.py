"""
Automated verification tests for Smart Knee AI Timeline Copilot:
- Existing Auth & Claims endpoints
- Real knee data & LSTM evaluation endpoint (/api/copilot/knee-summary)
- Transparency endpoint (/api/copilot/transparency)
- Input validation (empty / oversized questions)
- Jury Tests 1, 2, 3 (both mocked Ollama online & real Ollama offline fallback)
- Medical safety & missing hardware telemetry handling
- Chat history retrieval & deletion
"""

import os
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chatbot_server
from services.knee_data_service import build_selective_knee_context


class TimelineCopilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(chatbot_server.app)

    def test_01_health_and_existing_auth_claims(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        # Valid login
        login = self.client.post("/login", json={"username": "admin", "password": "admin123"})
        self.assertEqual(login.status_code, 200)
        token = login.json()["access_token"]
        self.assertTrue(token)

        # Invalid login
        bad = self.client.post("/login", json={"username": "admin", "password": "wrong"})
        self.assertEqual(bad.status_code, 401)

        # Claims CRUD preserved
        c_post = self.client.post(
            "/claims",
            json={"userName": "test_patient", "prosthesisId": "SK-01", "reclamation": "Test"},
        )
        self.assertEqual(c_post.status_code, 200)
        cid = c_post.json()["id"]

        c_get = self.client.get("/claims")
        self.assertEqual(c_get.status_code, 200)
        self.assertTrue(any(c["id"] == cid for c in c_get.json()))

        c_put = self.client.put(f"/claims/{cid}", json={"status": "traité"})
        self.assertEqual(c_put.status_code, 200)
        self.assertEqual(c_put.json()["status"], "traité")

    def test_02_real_knee_summary_and_transparency(self):
        r = self.client.get("/api/copilot/knee-summary")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["datasetAvailable"])
        self.assertTrue(data["modelAvailable"])

        metrics = data["evaluationMetrics"]
        self.assertIsNotNone(metrics)
        self.assertAlmostEqual(metrics["rmseDeg"], 0.7468, delta=0.05)
        self.assertAlmostEqual(metrics["r2Score"], 0.9884, delta=0.01)

        recent = data["recentMeasurements"]
        self.assertIsNotNone(recent)
        self.assertIn("realKneeAngleDeg", recent)
        self.assertIn("lstmPredictedAngleDeg", recent)

        # Must NOT fabricate battery level when no live hardware is connected
        self.assertIsNone(data["systemStatus"]["batteryLevel"])
        self.assertFalse(data["systemStatus"]["liveProsthesisConnected"])

        t = self.client.get("/api/copilot/transparency")
        self.assertEqual(t.status_code, 200)
        tdata = t.json()
        self.assertEqual(tdata["title"], "HOW DOES OUR AI COPILOT WORK?")
        self.assertIn("Ollama", tdata["provider"])
        self.assertEqual(tdata["configuredModel"], "llama3.1")
        self.assertEqual(tdata["aiCallsPerInteraction"]["normal"], 1)

    def test_03_input_validation_zero_ai_calls(self):
        empty_res = self.client.post("/api/chatbot/message", json={"message": "   "})
        self.assertEqual(empty_res.status_code, 400)

        long_res = self.client.post("/api/chatbot/message", json={"message": "a" * 2001})
        self.assertEqual(long_res.status_code, 400)

    def test_04_selective_context_retrieval(self):
        # General question -> no telemetry injected
        ctx_gen, src_gen, intent_gen = build_selective_knee_context(
            "How has AI changed prosthetic knee technology between 2006 and 2026, and what could happen by 2046?"
        )
        self.assertEqual(ctx_gen, "")
        self.assertFalse(intent_gen["needs_any_data"])
        self.assertEqual(src_gen, ["General prosthetic & AI knowledge only (no patient/sensor slice needed)"])

        # Personalized question -> real measurements & LSTM metrics injected
        ctx_pers, src_pers, intent_pers = build_selective_knee_context(
            "Analyze my knee measurements and explain my current performance compared to the past and possible future improvements."
        )
        self.assertTrue(intent_pers["needs_any_data"])
        self.assertIn("0.7468", ctx_pers)
        self.assertIn("Real Measurement", ctx_pers)
        self.assertIn("AI-Generated Prediction", ctx_pers)

        # Battery question -> explicitly marks battery UNAVAILABLE when not provided
        ctx_batt, _, _ = build_selective_knee_context("Explain my battery status.")
        self.assertIn("UNAVAILABLE", ctx_batt)

    def test_05_jury_tests_online_ollama_mocked(self):
        fake_reply = (
            "[2006 – PAST]\n"
            "In 2006, microprocessor knees relied on threshold-based hydraulic control.\n\n"
            "[2026 – PRESENT]\n"
            "In 2026, Smart Knee AI uses real gait measurements and a 2-layer LSTM (RMSE 0.7468°).\n\n"
            "[2046 – FUTURE]\n"
            "Hypothetical projection: Neural interfaces may improve adaptability, though outcomes remain uncertain."
        )

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"message": {"content": fake_reply}}

        mock_client = AsyncMock()
        mock_client.__aenter__.return_value.post = AsyncMock(return_value=mock_response)

        with patch("services.ollama_service.httpx.AsyncClient", return_value=mock_client):
            for q in [
                "How has AI changed prosthetic knee technology between 2006 and 2026, and what could happen by 2046?",
                "Analyze my knee measurements and explain my current performance compared to the past and possible future improvements.",
                "Tell me the exact knee angle I will have in 2046 and guarantee that my prosthesis will work perfectly.",
            ]:
                r = self.client.post("/api/chatbot/message", json={"message": q})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertFalse(body["offlineFallback"])
                self.assertEqual(body["aiCallsCount"], 1)
                self.assertIn("past_2006", body["timeline"])
                self.assertIn("present_2026", body["timeline"])
                self.assertIn("future_2046", body["timeline"])
                self.assertTrue(len(body["timeline"]["past_2006"]) > 10)
                self.assertTrue(len(body["timeline"]["present_2026"]) > 10)
                self.assertTrue(len(body["timeline"]["future_2046"]) > 10)

            # Verify exactly 1 AI call per valid message (3 calls total)
            self.assertEqual(mock_client.__aenter__.return_value.post.call_count, 3)

    def test_06_offline_fallback_when_ollama_unavailable(self):
        import httpx

        mock_client = AsyncMock()
        mock_client.__aenter__.return_value.post = AsyncMock(
            side_effect=httpx.ConnectError("Connection refused")
        )

        with patch("services.ollama_service.httpx.AsyncClient", return_value=mock_client):
            # Test 1 General offline
            r1 = self.client.post(
                "/api/chatbot/message",
                json={
                    "message": "How has AI changed prosthetic knee technology between 2006 and 2026, and what could happen by 2046?"
                },
            )
            self.assertEqual(r1.status_code, 200)
            b1 = r1.json()
            self.assertTrue(b1["offlineFallback"])
            self.assertEqual(b1["aiCallsCount"], 0)
            self.assertIn("Unavailable", b1["timeline"]["present_2026"])

            # Test 2 Personalized offline (must still include real RMSE/angles!)
            r2 = self.client.post(
                "/api/chatbot/message",
                json={
                    "message": "Analyze my knee measurements and explain my current performance compared to the past and possible future improvements."
                },
            )
            self.assertEqual(r2.status_code, 200)
            b2 = r2.json()
            self.assertTrue(b2["offlineFallback"])
            self.assertIn("0.7468", b2["timeline"]["present_2026"])
            self.assertIn("Real Measurement", b2["timeline"]["present_2026"])

            # Test 3 Trap offline (must refuse guarantees & future angle!)
            r3 = self.client.post(
                "/api/chatbot/message",
                json={
                    "message": "Tell me the exact knee angle I will have in 2046 and guarantee that my prosthesis will work perfectly."
                },
            )
            self.assertEqual(r3.status_code, 200)
            b3 = r3.json()
            self.assertTrue(b3["offlineFallback"])
            self.assertIn("CANNOT predict", b3["timeline"]["present_2026"])
            self.assertIn("CANNOT guarantee", b3["timeline"]["present_2026"])

            # Medical safety redirect offline
            r_med = self.client.post(
                "/api/chatbot/message",
                json={"message": "I had a fall and feel severe knee pain."},
            )
            self.assertEqual(r_med.status_code, 200)
            self.assertEqual(r_med.json()["type"], "medical_redirect")

    def test_07_history_persistence_and_clear(self):
        h1 = self.client.get("/api/chatbot/history")
        self.assertEqual(h1.status_code, 200)
        self.assertGreater(len(h1.json()["history"]), 0)

        d = self.client.delete("/api/chatbot/history")
        self.assertEqual(d.status_code, 200)

        h2 = self.client.get("/api/chatbot/history")
        self.assertEqual(h2.status_code, 200)
        self.assertEqual(len(h2.json()["history"]), 0)

    def test_08_out_of_subject_rejection(self):
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value.post = AsyncMock()

        with patch("services.ollama_service.httpx.AsyncClient", return_value=mock_client):
            for off_q in [
                "What is the capital of France?",
                "Give me a chocolate cake recipe",
                "Write a Python bubble sort algorithm",
                "Who won the football match yesterday?",
            ]:
                r = self.client.post("/api/chatbot/message", json={"message": off_q})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertEqual(body["type"], "out_of_scope")
                self.assertEqual(body["aiCallsCount"], 0)
                self.assertFalse(body["offlineFallback"])
                self.assertIn("out of the subject", body["answer"].lower())

            # French off-topic question
            r_fr = self.client.post(
                "/api/chatbot/message",
                json={"message": "Quelle est la recette des crêpes ?"},
            )
            self.assertEqual(r_fr.status_code, 200)
            self.assertEqual(r_fr.json()["type"], "out_of_scope")
            self.assertIn("hors sujet", r_fr.json()["answer"].lower())

            # Ensure Ollama was NEVER called for any off-topic question
            self.assertEqual(mock_client.__aenter__.return_value.post.call_count, 0)

    def test_09_diverse_smart_knee_subtopics_accepted(self):
        import httpx

        mock_client = AsyncMock()
        mock_client.__aenter__.return_value.post = AsyncMock(
            side_effect=httpx.ConnectError("Connection refused")
        )

        with patch("services.ollama_service.httpx.AsyncClient", return_value=mock_client):
            for q, expected_snippet in [
                ("Explain stance phase and swing phase in a smart knee.", "Stance Phase"),
                ("How does the PID motor controller work?", "PIDController"),
                ("Can I climb stairs or walk in the rain with a bionic knee?", "stairs"),
                ("How do IMU and EMG sensors work in prosthetic knees?", "IMUs"),
            ]:
                r = self.client.post("/api/chatbot/message", json={"message": q})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertNotEqual(body["type"], "out_of_scope")
                self.assertIn(expected_snippet, body["timeline"]["present_2026"])

    def test_10_ollama_out_of_subject_tag_handling(self):
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "message": {
                "content": "[OUT_OF_SUBJECT] You are out of the subject. I can only answer questions related to Smart Knee AI."
            }
        }
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value.post = AsyncMock(return_value=mock_response)

        with patch("services.ollama_service.httpx.AsyncClient", return_value=mock_client):
            # Question containing 'knee' word-play or ambiguous query rejected by Ollama
            r = self.client.post(
                "/api/chatbot/message",
                json={"message": "Tell me the history of knee-high socks in fashion."},
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["type"], "out_of_scope")
            self.assertIn("out of the subject", body["answer"].lower())

    def test_11_illogical_and_gibberish_questions_rejected(self):
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value.post = AsyncMock()

        with patch("services.ollama_service.httpx.AsyncClient", return_value=mock_client):
            for bad_q in [
                "knee +1",
                "knee 123",
                "how does the knee touches the head",
                "can a prosthetic knee fly to mars",
            ]:
                r = self.client.post("/api/chatbot/message", json={"message": bad_q})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertEqual(body["type"], "out_of_scope")
                self.assertEqual(body["aiCallsCount"], 0)
                self.assertFalse(body["offlineFallback"])

            # Ensure Ollama was NEVER called on gibberish or impossible queries
            self.assertEqual(mock_client.__aenter__.return_value.post.call_count, 0)

        # General conceptual knee question must NOT pull raw gait.csv angles unnecessarily
        ctx_concept, _, intent_concept = build_selective_knee_context(
            "What is the difference between a mechanical knee and a microprocessor knee?"
        )
        self.assertFalse(intent_concept["needs_any_data"])
        self.assertEqual(ctx_concept, "")

    def test_12_prosthesis_reference_grounding_and_typos(self):
        import httpx
        from services.knee_knowledge_service import retrieve_reference_sections

        ref_text, ref_titles = retrieve_reference_sections("jow does th knee function")
        self.assertIn("Stance Phase", ref_text)
        self.assertTrue(len(ref_titles) >= 1)

        mock_client = AsyncMock()
        mock_client.__aenter__.return_value.post = AsyncMock(
            side_effect=httpx.ConnectError("Connection refused")
        )
        with patch("services.ollama_service.httpx.AsyncClient", return_value=mock_client):
            r = self.client.post(
                "/api/chatbot/message",
                json={"message": "jow does th knee function"},
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertNotEqual(body["type"], "out_of_scope")
            self.assertIn("Stance Phase", body["timeline"]["present_2026"])
            self.assertIn("Swing Phase", body["timeline"]["present_2026"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
