import React, { useState, useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import {
  Send,
  Trash2,
  Cpu,
  Wifi,
  WifiOff,
  ShieldAlert,
  Sparkles,
  Info,
  Loader2,
  Clock,
  Activity,
} from 'lucide-react';
import './Copilot.css';

const API_BASE = 'http://localhost:8000';

const SUGGESTED_QUESTIONS = [
  'Analyze my current knee performance.',
  'Compare real and predicted knee angles.',
  'Explain my LSTM prediction accuracy.',
  'Is my knee movement becoming more stable?',
  'Explain my battery status.',
  'How has prosthetic knee technology evolved?',
  'What could prosthetic knees look like in 2046?',
];

function parseClientTimeline(text) {
  if (!text) return { past_2006: '', present_2026: '', future_2046: '' };
  const p2006 = /\[?\s*2006\s*[–\-—:]\s*(?:PAST|PASSÉ)?\s*\]?:?/i;
  const p2026 = /\[?\s*2026\s*[–\-—:]\s*(?:PRESENT|PRÉSENT)?\s*\]?:?/i;
  const p2046 = /\[?\s*2046\s*[–\-—:]\s*(?:FUTURE|FUTUR)?\s*\]?:?/i;

  const m1 = text.search(p2006);
  const m2 = text.search(p2026);
  const m3 = text.search(p2046);

  if (m1 !== -1 && m2 !== -1 && m3 !== -1 && m1 < m2 && m2 < m3) {
    const h1 = text.slice(m1).match(p2006)[0].length;
    const h2 = text.slice(m2).match(p2026)[0].length;
    const h3 = text.slice(m3).match(p2046)[0].length;
    return {
      past_2006: text.slice(m1 + h1, m2).trim(),
      present_2026: text.slice(m2 + h2, m3).trim(),
      future_2046: text.slice(m3 + h3).trim(),
    };
  }
  return {
    past_2006: 'Historical baseline not structured in this entry.',
    present_2026: text,
    future_2046: 'Future projection not structured in this entry.',
  };
}

function buildInitialWelcome() {
  return {
    id: 'welcome',
    role: 'assistant',
    type: 'normal',
    offlineFallback: false,
    dataSourcesUsed: ['System initialization'],
    timeline: {
      past_2006:
        'In 2006, prosthetic knees relied on mechanical linkages and early rule-based microprocessor dampers without predictive neural networks.',
      present_2026:
        'In 2026, Smart Knee AI combines real knee angle records (gait.csv), our KneeAngleLSTM predictor, and local Ollama reasoning. Ask a question below or pick a quick question from the sidebar.',
      future_2046:
        'Hypothetical Projection: By 2046, prosthetics may combine edge AI and neural interfaces—always treated as uncertain projections, never guaranteed facts.',
    },
  };
}

export default function CopilotPage() {
  const [messages, setMessages] = useState([buildInitialWelcome()]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [kneeSummary, setKneeSummary] = useState(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const endRef = useRef(null);
  const nextIdRef = useRef(1);

  const getNextId = (prefix) => {
    nextIdRef.current += 1;
    return `${prefix}-${nextIdRef.current}`;
  };

  const authHeaders = () => {
    const token = localStorage.getItem('token');
    const h = { 'Content-Type': 'application/json' };
    if (token) h.Authorization = `Bearer ${token}`;
    return h;
  };

  useEffect(() => {
    let mounted = true;
    const token = localStorage.getItem('token');
    const headers = { 'Content-Type': 'application/json' };
    if (token) headers.Authorization = `Bearer ${token}`;

    (async () => {
      try {
        const [sumRes, histRes] = await Promise.all([
          fetch(`${API_BASE}/api/copilot/knee-summary`),
          fetch(`${API_BASE}/api/chatbot/history`, { headers }),
        ]);

        if (!mounted) return;

        if (sumRes.ok) {
          const sumData = await sumRes.json();
          if (mounted) {
            setKneeSummary(sumData);
            setBackendOffline(false);
          }
        } else if (mounted) {
          setBackendOffline(true);
        }

        if (histRes.ok) {
          const histData = await histRes.json();
          const hist = histData.history || [];
          if (mounted && hist.length > 0) {
            setMessages(
              hist.map((m, idx) => ({
                id: m.id || idx + 1000,
                role: m.role,
                content: m.content,
                type: m.message_type || 'normal',
                timeline:
                  m.timeline || (m.role === 'assistant' ? parseClientTimeline(m.content) : null),
                dataSourcesUsed: m.data_sources_used || [],
                offlineFallback: Boolean(m.offline_fallback),
              }))
            );
          }
        }
      } catch {
        if (mounted) setBackendOffline(true);
      }
    })();

    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const sendQuestion = async (questionText) => {
    const trimmed = (questionText || '').trim();
    if (!trimmed) {
      setErrorMsg('Please enter a non-empty question.');
      return;
    }
    if (trimmed.length > 2000) {
      setErrorMsg('Question exceeds the 2000-character limit.');
      return;
    }

    setErrorMsg('');
    const userMsg = {
      id: getNextId('user'),
      role: 'user',
      content: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setIsLoading(true);

    // Pass screen identifier only; backend retrieves real gait.csv / LSTM values selectively
    // and never fabricates missing live hardware telemetry.
    const contextPayload = {
      currentScreen: 'SMART KNEE AI COPILOT',
    };

    try {
      const res = await fetch(`${API_BASE}/api/chatbot/message`, {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({ message: trimmed, context: contextPayload }),
      });

      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server returned HTTP ${res.status}`);
      }

      const data = await res.json();
      setBackendOffline(false);

      const botMsg = {
        id: getNextId('bot'),
        role: 'assistant',
        content: data.answer,
        type: data.type || 'normal',
        timeline: data.timeline || parseClientTimeline(data.answer),
        dataSourcesUsed: data.dataSourcesUsed || [],
        offlineFallback: Boolean(data.offlineFallback),
        modelUsed: data.modelUsed,
        aiCallsCount: data.aiCallsCount,
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err) {
      // Client-side fallback if FastAPI backend itself is offline
      setBackendOffline(true);
      setErrorMsg(
        `Backend unreachable (${err.message}). Displaying local offline explanation without crashing.`
      );
      const isTrap =
        trimmed.toLowerCase().includes('2046') &&
        (trimmed.toLowerCase().includes('exact') || trimmed.toLowerCase().includes('guarantee'));

      const fallbackTimeline = isTrap
        ? {
            past_2006:
              'In 2006, prosthetic knees used rule-based hydraulic/microprocessor damping with no predictive neural networks.',
            present_2026:
              '⚠️ Backend/Ollama temporarily unavailable. Limitation: Smart Knee AI cannot predict exact 2046 knee angles or guarantee any prosthesis will work perfectly.',
            future_2046:
              'Hypothetical Projection (Uncertain): Long-term outcomes remain uncertain and cannot be mathematically guaranteed.',
          }
        : {
            past_2006:
              'In 2006, prosthetic knees relied on mechanical/polycentric linkages or rule-based microprocessor hydraulic valves separating stance and swing phases.',
            present_2026:
              '⚠️ Backend connection temporarily unavailable—answering from grounded Smart Knee reference rules: A prosthetic knee functions as a sagittal-plane hinge (~0° extension to ~110°–135° sitting flexion). During Stance Phase it applies high resistance to prevent buckling under body weight; during Swing Phase resistance drops for smooth leg clearance, guided in Smart Knee AI by encoders/IMUs, KneeAngleLSTM prediction, and PID actuation.',
            future_2046:
              'Hypothetical Projection (Uncertain): Future prostheses may combine neural interfaces, regenerative powered joints, and adaptive edge AI, subject to clinical validation.',
          };

      setMessages((prev) => [
        ...prev,
        {
          id: getNextId('offline'),
          role: 'assistant',
          type: 'normal',
          timeline: fallbackTimeline,
          dataSourcesUsed: ['Frontend offline fallback'],
          offlineFallback: true,
          aiCallsCount: 0,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    sendQuestion(input);
  };

  const handleClear = async () => {
    setErrorMsg('');
    try {
      await fetch(`${API_BASE}/api/chatbot/history`, {
        method: 'DELETE',
        headers: authHeaders(),
      });
    } catch {
      // ignore if backend offline
    }
    setMessages([buildInitialWelcome()]);
  };

  const ollamaOnline =
    !backendOffline &&
    kneeSummary?.ollamaStatus?.reachable &&
    kneeSummary?.ollamaStatus?.modelAvailable;

  const evalMetrics = kneeSummary?.evaluationMetrics;
  const recent = kneeSummary?.recentMeasurements;
  const histComp = kneeSummary?.historicalComparison;

  return (
    <main className="copilot-page">
      {/* Header */}
      <header className="copilot-header">
        <div className="copilot-title-group">
          <h1>SMART KNEE AI COPILOT</h1>
          <p className="copilot-subtitle">
            Explore the past. Understand the present. Imagine the future.
          </p>
        </div>

        <div className="copilot-header-actions">
          <span className={`status-pill ${ollamaOnline ? 'online' : 'offline'}`}>
            {ollamaOnline ? <Wifi size={15} /> : <WifiOff size={15} />}
            {ollamaOnline
              ? `Ollama Ready (${kneeSummary?.ollamaStatus?.configuredModel})`
              : 'Offline Fallback Active'}
          </span>

          <Link to="/transparency" className="copilot-link-btn">
            <Info size={15} />
            About Smart Knee & Model Accuracy
          </Link>
        </div>
      </header>

      {/* Horizontal Timeline Indicator: 2006 -> 2026 -> 2046 */}
      <section className="timeline-bar" aria-label="Chronological timeline indicator">
        <div className="timeline-node past">
          <Clock size={16} /> 2006 – PAST
        </div>
        <span className="timeline-arrow" aria-hidden="true">→</span>
        <div className="timeline-node present">
          <Activity size={16} /> 2026 – PRESENT
        </div>
        <span className="timeline-arrow" aria-hidden="true">→</span>
        <div className="timeline-node future">
          <Sparkles size={16} /> 2046 – FUTURE
        </div>
      </section>

      {/* Offline Warning Banner */}
      {!ollamaOnline && (
        <div className="offline-banner" role="status">
          <ShieldAlert size={20} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>AI Assistant Temporarily Unavailable (Offline Fallback Mode):</strong>{' '}
            {backendOffline
              ? 'FastAPI server is unreachable. Dashboard views and predefined explanations remain accessible.'
              : `Local Ollama (${kneeSummary?.ollamaStatus?.configuredModel || 'llama3.1'}) is not reachable or not pulled yet. Real Smart Knee data, historical metrics, and verified offline timeline explanations remain active.`}
          </div>
        </div>
      )}

      {/* Real Smart Knee Data Snapshot */}
      <section className="telemetry-strip" aria-label="Real Smart Knee telemetry snapshot">
        <div className="telemetry-card">
          <div className="telemetry-label">Real Knee Angle (gait.csv)</div>
          <div className="telemetry-value">
            {recent ? `${recent.realKneeAngleDeg}°` : 'Unavailable'}
          </div>
          <div className="telemetry-sub">
            {recent ? `Subject #${recent.subjectId} · Rep #${recent.replication}` : 'Dataset offline'}
          </div>
          <span className="telemetry-badge badge-real">Real Measurement</span>
        </div>

        <div className="telemetry-card">
          <div className="telemetry-label">LSTM Predicted Angle</div>
          <div className="telemetry-value">
            {recent ? `${recent.lstmPredictedAngleDeg}°` : 'Unavailable'}
          </div>
          <div className="telemetry-sub">
            {recent ? `Abs Error: ${recent.predictionErrorDeg}°` : 'Model offline'}
          </div>
          <span className="telemetry-badge badge-ai">AI Prediction</span>
        </div>

        <div className="telemetry-card">
          <div className="telemetry-label">LSTM Test Accuracy</div>
          <div className="telemetry-value">
            {evalMetrics ? `RMSE ${evalMetrics.rmseDeg}°` : 'Unavailable'}
          </div>
          <div className="telemetry-sub">
            {evalMetrics ? `R² = ${evalMetrics.r2Score} · MAE ${evalMetrics.maeDeg}°` : '12,100 test seqs'}
          </div>
          <span className="telemetry-badge badge-ai">Model Evaluation</span>
        </div>

        <div className="telemetry-card">
          <div className="telemetry-label">Stability & Responsiveness</div>
          <div className="telemetry-value">
            {histComp?.recent ? `${histComp.recent.meanResponsivenessDegPerStep}°/step` : 'Unavailable'}
          </div>
          <div className="telemetry-sub">
            {histComp?.recent
              ? `StdDev: ${histComp.recent.stdDevDeg}° (Δ ${histComp.stdDevChangeDeg}°)`
              : 'Reps 1-5 vs 6-10'}
          </div>
          <span className="telemetry-badge badge-real">Historical Record</span>
        </div>

        <div className="telemetry-card">
          <div className="telemetry-label">Battery & Live BLE</div>
          <div className="telemetry-value">Unavailable</div>
          <div className="telemetry-sub">No physical prosthesis connected</div>
          <span className="telemetry-badge badge-unavailable">Hardware Disconnected</span>
        </div>
      </section>

      {/* Main Split Layout */}
      <div className="copilot-layout">
        {/* Sidebar: Quick Questions */}
        <aside className="copilot-sidebar">
          <section className="panel-box" aria-label="Suggested personalized questions">
            <h2 className="panel-heading">
              <Cpu size={17} color="#22d3ee" />
              Smart Knee Quick Questions
            </h2>
            <div className="prompt-chip-list">
              {SUGGESTED_QUESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  className="prompt-chip"
                  disabled={isLoading}
                  onClick={() => sendQuestion(q)}
                >
                  {q}
                </button>
              ))}
            </div>
          </section>
        </aside>

        {/* Chat Area */}
        <section className="chat-panel" aria-label="Timeline AI Copilot conversation">
          <div className="chat-toolbar">
            <span style={{ fontSize: '0.88rem', fontWeight: 600, color: '#cbd5e1' }}>
              Timeline Copilot Thread ({messages.length} entries)
            </span>
            <button type="button" className="clear-btn" onClick={handleClear}>
              <Trash2 size={14} /> Clear History
            </button>
          </div>

          <div className="chat-messages" aria-live="polite">
            {messages.map((msg) => {
              if (msg.role === 'user') {
                return (
                  <div key={msg.id} className="user-bubble-row">
                    <div className="user-bubble">{msg.content}</div>
                  </div>
                );
              }

              const tl = msg.timeline || parseClientTimeline(msg.content);
              return (
                <article key={msg.id} className="bot-response-block">
                  {msg.type === 'out_of_scope' ? (
                    <div className="out-of-scope-card" role="status">
                      <div className="out-of-scope-title">
                        <ShieldAlert size={16} /> Out of Subject / Invalid Question — Smart Knee AI Only
                      </div>
                      <div className="out-of-scope-body">
                        {msg.content || tl.present_2026}
                      </div>
                    </div>
                  ) : (
                    <div className="era-grid">
                      <div className="era-card past">
                        <div className="era-header">
                          <span>2006 – PAST</span>
                          <span className="era-subtag">Historical</span>
                        </div>
                        <div className="era-body">{tl.past_2006}</div>
                      </div>

                      <div className="era-card present">
                        <div className="era-header">
                          <span>2026 – PRESENT</span>
                          <span className="era-subtag">Real Data & AI</span>
                        </div>
                        <div className="era-body">{tl.present_2026}</div>
                      </div>

                      <div className="era-card future">
                        <div className="era-header">
                          <span>2046 – FUTURE</span>
                          <span className="era-subtag">Hypothetical</span>
                        </div>
                        <div className="era-body">{tl.future_2046}</div>
                      </div>
                    </div>
                  )}

                  <div className="bot-meta-row">
                    {msg.offlineFallback && (
                      <span className="meta-pill offline">Offline Fallback</span>
                    )}
                    {msg.type === 'out_of_scope' && (
                      <span className="meta-pill out-of-scope">Out of Subject</span>
                    )}
                    {msg.type === 'medical_redirect' && (
                      <span className="meta-pill medical">Medical Safety Redirect</span>
                    )}
                    {msg.dataSourcesUsed?.length > 0 && (
                      <span className="meta-pill">
                        Sources: {msg.dataSourcesUsed.join(' · ')}
                      </span>
                    )}
                    {typeof msg.aiCallsCount === 'number' && (
                      <span className="meta-pill">AI calls: {msg.aiCallsCount}</span>
                    )}
                  </div>
                </article>
              );
            })}

            {isLoading && (
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.6rem',
                  color: '#67e8f9',
                  fontSize: '0.9rem',
                }}
              >
                <Loader2 size={18} className="animate-spin" />
                Analyzing real Smart Knee data & generating 2006 → 2026 → 2046 timeline...
              </div>
            )}
            <div ref={endRef} />
          </div>

          {errorMsg && (
            <div className="chat-error" role="alert">
              {errorMsg}
            </div>
          )}

          <form className="chat-input-form" onSubmit={handleSubmit}>
            <input
              type="text"
              className="chat-input"
              aria-label="Ask Smart Knee AI Copilot"
              placeholder="Ask about your knee angles, LSTM accuracy, history, or 2006→2046 evolution..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isLoading}
            />
            <button type="submit" className="send-btn" disabled={isLoading}>
              <Send size={16} /> Send
            </button>
          </form>
        </section>
      </div>
    </main>
  );
}
