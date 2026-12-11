"use client";
import { useState } from "react";

// ── Types ─────────────────────────────────────────────────────────────────────
interface AnalysisResult {
  "Source Credibility": number;
  "Grammar Quality": number;
  "Sentiment Intensity": number;
  "Clickbait Score": number;
  "Subjectivity Score": number;
  bert_fake_prob: number;
  prediction_score: number;
  overall_output: "REAL" | "UNCERTAIN" | "FAKE";
}

// ── Circular gauge SVG ────────────────────────────────────────────────────────
function CircleGauge({ value, label, color }: { value: number; label: string; color: string }) {
  const r = 38;
  const circ = 2 * Math.PI * r;
  const dash = (value * circ).toFixed(1);
  const gap  = (circ - value * circ).toFixed(1);

  return (
    <div className="flex flex-col items-center gap-2">
      <svg width="96" height="96" viewBox="0 0 96 96">
        <circle cx="48" cy="48" r={r} fill="none" stroke="#1a1d2e" strokeWidth="8" />
        <circle
          cx="48" cy="48" r={r}
          fill="none"
          stroke={color}
          strokeWidth="8"
          strokeDasharray={`${dash} ${gap}`}
          strokeLinecap="round"
          transform="rotate(-90 48 48)"
          style={{ filter: `drop-shadow(0 0 6px ${color}88)` }}
        />
        <text x="48" y="44" textAnchor="middle" fill="#e2e8f0"
          fontFamily="'Space Mono', monospace" fontSize="14" fontWeight="700">
          {Math.round(value * 100)}%
        </text>
        <text x="48" y="58" textAnchor="middle" fill="#4a5568"
          fontFamily="'Space Mono', monospace" fontSize="7">
          score
        </text>
      </svg>
      <span className="gauge-label">{label}</span>
    </div>
  );
}

// ── Bar metric ────────────────────────────────────────────────────────────────
function BarMetric({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="bar-card">
      <div className="bar-header">
        <span className="bar-label">{label}</span>
        <span className="bar-value" style={{ color }}>{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="bar-bg">
        <div
          className="bar-fill"
          style={{ width: `${value * 100}%`, background: color, boxShadow: `0 0 8px ${color}66` }}
        />
      </div>
    </div>
  );
}

// ── Main page ─────────────────────────────────────────────────────────────────
export default function Home() {
  const [news,   setNews]   = useState("");
  const [source, setSource] = useState("");
  const [model,  setModel]  = useState<"gemini" | "ollama">("gemini");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState("");

  async function handleAnalyze() {
    if (!news.trim()) { setError("Please enter a news article."); return; }
    setError("");
    setLoading(true);
    setResult(null);
    try {
      const res = await fetch("http://localhost:8000/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ news, source, model }),
      });
      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      const data: AnalysisResult = await res.json();
      setResult(data);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to reach API. Is FastAPI running on port 8000?");
    } finally {
      setLoading(false);
    }
  }

  const verdictConfig = {
    REAL:      { color: "#b8ff57", bg: "rgba(184,255,87,0.07)",  border: "#b8ff57", emoji: "✅" },
    UNCERTAIN: { color: "#ffd740", bg: "rgba(255,215,64,0.07)",  border: "#ffd740", emoji: "⚠️" },
    FAKE:      { color: "#ff3f6c", bg: "rgba(255,63,108,0.07)",  border: "#ff3f6c", emoji: "❌" },
  };

  const gauges = result ? [
    { label: "BERT Fake",    value: result.bert_fake_prob,          color: "#ff3f6c" },
    { label: "Credibility",  value: result["Source Credibility"],   color: "#00e5ff" },
    { label: "Grammar",      value: result["Grammar Quality"],      color: "#b8ff57" },
    { label: "Sentiment",    value: result["Sentiment Intensity"],  color: "#ffd740" },
    { label: "Clickbait",    value: result["Clickbait Score"],      color: "#ff6e40" },
    { label: "Subjectivity", value: result["Subjectivity Score"],   color: "#ce93d8" },
  ] : [];

  const bars = result ? [
    { label: "BERT Fake Probability", value: result.bert_fake_prob,         color: "#ff3f6c" },
    { label: "Source Credibility",    value: result["Source Credibility"],  color: "#00e5ff" },
    { label: "Grammar Quality",       value: result["Grammar Quality"],     color: "#b8ff57" },
    { label: "Sentiment Intensity",   value: result["Sentiment Intensity"], color: "#ffd740" },
    { label: "Clickbait Score",       value: result["Clickbait Score"],     color: "#ff6e40" },
    { label: "Subjectivity Score",    value: result["Subjectivity Score"],  color: "#ce93d8" },
    { label: "Final Fuzzy Score",     value: result.prediction_score,
      color: result ? verdictConfig[result.overall_output].color : "#fff" },
  ] : [];

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

        body {
          background: #080a10;
          color: #e2e8f0;
          font-family: 'Syne', sans-serif;
          min-height: 100vh;
        }

        .wrapper {
          max-width: 860px;
          margin: 0 auto;
          padding: 48px 24px 80px;
        }

        /* Header */
        .header { margin-bottom: 40px; }
        .logo {
          font-size: 38px;
          font-weight: 800;
          background: linear-gradient(90deg, #00e5ff, #b8ff57);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
          letter-spacing: -1px;
        }
        .tagline {
          font-family: 'Space Mono', monospace;
          font-size: 11px;
          color: #4a5568;
          margin-top: 6px;
          letter-spacing: 2px;
          text-transform: uppercase;
        }

        /* Model toggle */
        .model-row {
          display: flex;
          gap: 10px;
          margin-bottom: 20px;
        }
        .model-btn {
          font-family: 'Space Mono', monospace;
          font-size: 12px;
          padding: 8px 20px;
          border-radius: 6px;
          border: 1px solid #1e2130;
          background: #12141a;
          color: #4a5568;
          cursor: pointer;
          transition: all 0.2s;
          letter-spacing: 1px;
        }
        .model-btn.active {
          border-color: #00e5ff;
          color: #00e5ff;
          background: rgba(0,229,255,0.08);
          box-shadow: 0 0 12px rgba(0,229,255,0.15);
        }

        /* Input fields */
        .input-row { display: grid; grid-template-columns: 1fr 2fr; gap: 12px; margin-bottom: 12px; }
        .input-group { display: flex; flex-direction: column; gap: 6px; }
        .input-label {
          font-family: 'Space Mono', monospace;
          font-size: 10px;
          color: #4a5568;
          text-transform: uppercase;
          letter-spacing: 1.5px;
        }
        input, textarea {
          background: #12141a;
          border: 1px solid #1e2130;
          border-radius: 8px;
          color: #e2e8f0;
          font-family: 'Space Mono', monospace;
          font-size: 13px;
          padding: 12px 14px;
          outline: none;
          resize: none;
          transition: border-color 0.2s, box-shadow 0.2s;
          width: 100%;
        }
        input:focus, textarea:focus {
          border-color: #00e5ff;
          box-shadow: 0 0 0 2px rgba(0,229,255,0.1);
        }

        /* Analyze button */
        .analyze-btn {
          width: 100%;
          padding: 14px;
          background: linear-gradient(135deg, #00e5ff, #007cf0);
          border: none;
          border-radius: 8px;
          color: #000;
          font-family: 'Syne', sans-serif;
          font-weight: 800;
          font-size: 15px;
          letter-spacing: 2px;
          cursor: pointer;
          margin-top: 8px;
          transition: transform 0.2s, box-shadow 0.2s;
        }
        .analyze-btn:hover:not(:disabled) {
          transform: translateY(-2px);
          box-shadow: 0 8px 24px rgba(0,229,255,0.3);
        }
        .analyze-btn:disabled { opacity: 0.5; cursor: not-allowed; }

        /* Error */
        .error-box {
          background: rgba(255,63,108,0.08);
          border: 1px solid #ff3f6c44;
          border-radius: 8px;
          padding: 12px 16px;
          margin-top: 12px;
          font-family: 'Space Mono', monospace;
          font-size: 12px;
          color: #ff3f6c;
        }

        /* Loading */
        .loading-row {
          display: flex;
          align-items: center;
          gap: 10px;
          margin-top: 24px;
          font-family: 'Space Mono', monospace;
          font-size: 12px;
          color: #4a5568;
        }
        .spinner {
          width: 18px; height: 18px;
          border: 2px solid #1e2130;
          border-top-color: #00e5ff;
          border-radius: 50%;
          animation: spin 0.8s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        /* Section divider */
        .section-title {
          font-family: 'Space Mono', monospace;
          font-size: 10px;
          text-transform: uppercase;
          letter-spacing: 2px;
          color: #2d3748;
          border-bottom: 1px solid #1a1d2e;
          padding-bottom: 8px;
          margin: 32px 0 16px;
        }

        /* Verdict */
        .verdict-box {
          border-radius: 14px;
          padding: 32px;
          text-align: center;
          margin-top: 28px;
          border: 1.5px solid;
          position: relative;
          overflow: hidden;
        }
        .verdict-emoji { font-size: 40px; margin-bottom: 8px; }
        .verdict-label {
          font-family: 'Syne', sans-serif;
          font-size: 40px;
          font-weight: 800;
          letter-spacing: 4px;
        }
        .verdict-sub {
          font-family: 'Space Mono', monospace;
          font-size: 12px;
          color: #4a5568;
          margin-top: 8px;
        }

        /* Gauges */
        .gauges-grid {
          display: grid;
          grid-template-columns: repeat(6, 1fr);
          gap: 8px;
        }
        .gauge-label {
          font-family: 'Space Mono', monospace;
          font-size: 9px;
          color: #4a5568;
          text-transform: uppercase;
          letter-spacing: 1px;
          text-align: center;
        }

        /* Bar cards */
        .bar-card {
          background: #12141a;
          border: 1px solid #1a1d2e;
          border-radius: 10px;
          padding: 14px 16px;
          margin-bottom: 8px;
          position: relative;
          overflow: hidden;
        }
        .bar-card::before {
          content: '';
          position: absolute;
          top: 0; left: 0; right: 0; height: 2px;
          background: linear-gradient(90deg, #00e5ff22, transparent);
        }
        .bar-header { display: flex; justify-content: space-between; margin-bottom: 8px; }
        .bar-label {
          font-family: 'Space Mono', monospace;
          font-size: 11px;
          color: #4a5568;
          text-transform: uppercase;
          letter-spacing: 1px;
        }
        .bar-value {
          font-family: 'Space Mono', monospace;
          font-size: 12px;
          font-weight: 700;
        }
        .bar-bg {
          background: #1a1d2e;
          border-radius: 99px;
          height: 6px;
          overflow: hidden;
        }
        .bar-fill {
          height: 6px;
          border-radius: 99px;
          transition: width 0.8s cubic-bezier(0.4,0,0.2,1);
        }

        @media (max-width: 600px) {
          .input-row { grid-template-columns: 1fr; }
          .gauges-grid { grid-template-columns: repeat(3, 1fr); }
          .logo { font-size: 28px; }
        }
      `}</style>

      <div className="wrapper">
        {/* Header */}
        <div className="header">
          <div className="logo">FakeScope</div>
          <div className="tagline">Multi-signal fake news detector · BERT + LLM + Fuzzy Logic</div>
        </div>

        {/* Model toggle */}
        <div className="model-row">
          {(["gemini", "ollama"] as const).map((m) => (
            <button
              key={m}
              className={`model-btn ${model === m ? "active" : ""}`}
              onClick={() => setModel(m)}
            >
              {m.toUpperCase()}
            </button>
          ))}
        </div>

        {/* Inputs */}
        <div className="input-row">
          <div className="input-group">
            <label className="input-label">News Source</label>
            <input
              value={source}
              onChange={(e) => setSource(e.target.value)}
              placeholder="e.g. BBC, Kantipur..."
            />
          </div>
          <div className="input-group">
            <label className="input-label">Article Text</label>
            <textarea
              rows={5}
              value={news}
              onChange={(e) => setNews(e.target.value)}
              placeholder="Paste the news article here..."
            />
          </div>
        </div>

        <button className="analyze-btn" onClick={handleAnalyze} disabled={loading}>
          {loading ? "ANALYZING..." : "⚡  ANALYZE"}
        </button>

        {error && <div className="error-box">⚠ {error}</div>}

        {loading && (
          <div className="loading-row">
            <div className="spinner" />
            Running LLM signals + BERT + Fuzzy Logic...
          </div>
        )}

        {/* Results */}
        {result && (() => {
          const vc = verdictConfig[result.overall_output];
          return (
            <>
              {/* Verdict */}
              <div
                className="verdict-box"
                style={{ background: vc.bg, borderColor: vc.border }}
              >
                <div className="verdict-emoji">{vc.emoji}</div>
                <div className="verdict-label" style={{ color: vc.color }}>
                  {result.overall_output}
                </div>
                <div className="verdict-sub">
                  Fuzzy Score: {result.prediction_score.toFixed(3)} / 1.000
                </div>
              </div>

              {/* Circular gauges */}
              <div className="section-title">Signal Overview</div>
              <div className="gauges-grid">
                {gauges.map((g) => (
                  <CircleGauge key={g.label} {...g} />
                ))}
              </div>

              {/* Bar metrics */}
              <div className="section-title">Detailed Metrics</div>
              {bars.map((b) => (
                <BarMetric key={b.label} {...b} />
              ))}
            </>
          );
        })()}
      </div>
    </>
  );
}