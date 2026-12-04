import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowLeft,
  Cpu,
  ShieldCheck,
  Sparkles,
  Target,
  Activity,
} from 'lucide-react';
import './Copilot.css';

const API_BASE = 'http://localhost:8000';

const DEFAULT_METRICS = {
  testSequences: 12100,
  rmseDeg: 0.7468,
  maeDeg: 0.1928,
  r2Score: 0.9884,
  normalizedAccuracyPct: 99.47,
};

export default function TransparencyPage() {
  const [metrics, setMetrics] = useState(DEFAULT_METRICS);
  const [modelName, setModelName] = useState('llama3.1');
  const [ollamaOnline, setOllamaOnline] = useState(false);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/api/copilot/transparency`)
      .then((res) => {
        if (!res.ok) throw new Error('HTTP error');
        return res.json();
      })
      .then((data) => {
        if (!active) return;
        if (data.kneeDataAccess?.evaluationMetrics) {
          setMetrics(data.kneeDataAccess.evaluationMetrics);
        }
        if (data.configuredModel) {
          setModelName(data.configuredModel);
        }
        setOllamaOnline(
          Boolean(data.ollamaStatus?.reachable && data.ollamaStatus?.modelAvailable)
        );
      })
      .catch(() => {
        // Keep verified default metrics if backend is temporarily unreachable
      });

    return () => {
      active = false;
    };
  }, []);

  return (
    <main className="copilot-page" style={{ maxWidth: '980px' }}>
      <header className="copilot-header">
        <div className="copilot-title-group">
          <h1>SMART KNEE AI — PROJECT GUIDE</h1>
          <p className="copilot-subtitle">
            A simple overview of how Smart Knee AI works and how accurate our LSTM prediction model is.
          </p>
        </div>

        <div className="copilot-header-actions">
          <Link to="/" className="copilot-link-btn">
            <ArrowLeft size={15} /> Back to AI Copilot
          </Link>
        </div>
      </header>

      {/* Model Accuracy Highlights */}
      <section className="telemetry-strip" aria-label="LSTM Model Accuracy">
        <div className="telemetry-card">
          <div className="telemetry-label">Model Accuracy</div>
          <div className="telemetry-value" style={{ color: '#34d399' }}>
            {metrics.normalizedAccuracyPct}%
          </div>
          <div className="telemetry-sub">
            Normalized accuracy on {metrics.testSequences.toLocaleString()} test sequences
          </div>
        </div>

        <div className="telemetry-card">
          <div className="telemetry-label">R² Score</div>
          <div className="telemetry-value" style={{ color: '#22d3ee' }}>
            {metrics.r2Score}
          </div>
          <div className="telemetry-sub">
            {(metrics.r2Score * 100).toFixed(2)}% movement variance explained
          </div>
        </div>

        <div className="telemetry-card">
          <div className="telemetry-label">Mean Error (MAE)</div>
          <div className="telemetry-value" style={{ color: '#60a5fa' }}>
            {metrics.maeDeg}°
          </div>
          <div className="telemetry-sub">Average angle error under 0.2°</div>
        </div>

        <div className="telemetry-card">
          <div className="telemetry-label">RMSE</div>
          <div className="telemetry-value" style={{ color: '#c084fc' }}>
            {metrics.rmseDeg}°
          </div>
          <div className="telemetry-sub">Root mean squared error (&lt; 1°)</div>
        </div>
      </section>

      {/* Simple Project Document */}
      <article className="panel-box" style={{ padding: '1.65rem', lineHeight: 1.7 }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.35rem' }}>
          <section>
            <h2 className="panel-heading" style={{ fontSize: '1.08rem', color: '#67e8f9' }}>
              <Activity size={18} /> 1. What Is Smart Knee AI?
            </h2>
            <p style={{ color: '#cbd5e1', fontSize: '0.94rem' }}>
              <strong>Smart Knee AI</strong> is an intelligent assistant and biomechanics system for
              above-knee prostheses. Instead of acting like a simple mechanical hinge, it tracks
              walking knee angles, predicts the next movement step in real time, and lets users ask
              questions about prosthetic knee technology, gait stability, and model performance.
            </p>
          </section>

          <section>
            <h2 className="panel-heading" style={{ fontSize: '1.08rem', color: '#60a5fa' }}>
              <Target size={18} /> 2. How Accurate Is the AI Knee-Angle Model?
            </h2>
            <p style={{ color: '#cbd5e1', fontSize: '0.94rem' }}>
              Our movement predictor (<code>KneeAngleLSTM</code>, a 2-layer LSTM neural network)
              reads the last <strong>20 walking angle steps</strong> from real gait recordings (
              <code>data/raw/gait.csv</code>) to forecast the next knee angle. When evaluated on{' '}
              <strong>{metrics.testSequences.toLocaleString()}</strong> unseen test sequences from
              independent subjects, it achieved an <strong>R² of {metrics.r2Score}</strong>, a{' '}
              <strong>Mean Absolute Error (MAE) of {metrics.maeDeg}°</strong>, an{' '}
              <strong>RMSE of {metrics.rmseDeg}°</strong>, and{' '}
              <strong>{metrics.normalizedAccuracyPct}%</strong> normalized accuracy.
            </p>
          </section>

          <section>
            <h2 className="panel-heading" style={{ fontSize: '1.08rem', color: '#c084fc' }}>
              <Sparkles size={18} /> 3. How the Timeline AI Copilot Works
            </h2>
            <p style={{ color: '#cbd5e1', fontSize: '0.94rem' }}>
              The Copilot runs 100% locally via <strong>Ollama</strong> (<code>{modelName}</code> —{' '}
              {ollamaOnline ? 'currently online' : 'offline fallback ready'}). Every valid Smart
              Knee question makes at most <strong>1 local AI call</strong>, pulls only the real data
              needed, and answers across three clear eras: <strong>2006 – Past</strong>,{' '}
              <strong>2026 – Present</strong> (real metrics), and <strong>2046 – Future</strong>{' '}
              (uncertain scientific projections).
            </p>
          </section>

          <section>
            <h2 className="panel-heading" style={{ fontSize: '1.08rem', color: '#34d399' }}>
              <ShieldCheck size={18} /> 4. Safety, Topic Scope & Privacy
            </h2>
            <p style={{ color: '#cbd5e1', fontSize: '0.94rem' }}>
              The Copilot answers <strong>only realistic Smart Knee AI questions</strong> (off-topic
              or illogical prompts are rejected with 0 AI calls). All data stays local on your PC,
              disconnected hardware metrics (like live battery when no physical knee is paired) are
              never invented, and the assistant never replaces a doctor or certified prosthetist.
            </p>
          </section>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '0.55rem',
              paddingTop: '0.65rem',
              borderTop: '1px solid #26354d',
              color: '#94a3b8',
              fontSize: '0.84rem',
            }}
          >
            <Cpu size={15} />
            <span>
              Evaluated with <code>models/best_lstm_model.pth</code> · Powered locally by Ollama (
              <code>{modelName}</code>)
            </span>
          </div>
        </div>
      </article>
    </main>
  );
}
