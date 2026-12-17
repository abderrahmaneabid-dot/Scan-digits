import { useEffect, useRef, useState } from "react";

const API_BASE = "http://127.0.0.1:8000";
const PAD_W = 900;
const PAD_H = 300;
const LOW_CONF = 0.7;

export default function App() {
  const [apiState, setApiState] = useState({ status: "checking", detail: "" });
  const [mode, setMode] = useState("draw"); // "draw" | "upload"
  const [viewLayer, setViewLayer] = useState("original"); // "original" | "binary"
  const [hasInk, setHasInk] = useState(false);
  const [canUndo, setCanUndo] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [copied, setCopied] = useState(false);

  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);
  const drawingRef = useRef(false);
  const lastPtRef = useRef(null);
  const historyRef = useRef([]);

  useEffect(() => {
    let alive = true;
    fetch(`${API_BASE}/health`)
      .then((res) =>
        res.ok ? res.json() : Promise.reject(new Error("offline")),
      )
      .then((data) => {
        if (alive)
          setApiState({
            status: "ok",
            detail: `${data.model} · ${data.device}`,
          });
      })
      .catch(() => {
        if (alive) setApiState({ status: "err", detail: "api offline" });
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    resetCanvas();
  }, []);

  function resetCanvas() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, PAD_W, PAD_H);
    historyRef.current = [];
    setHasInk(false);
    setCanUndo(false);
  }

  function snapshotCanvas() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    historyRef.current.push(ctx.getImageData(0, 0, PAD_W, PAD_H));
    if (historyRef.current.length > 20) historyRef.current.shift();
    setCanUndo(true);
  }

  function undoCanvas() {
    const canvas = canvasRef.current;
    if (!canvas || historyRef.current.length === 0) return;
    const ctx = canvas.getContext("2d");
    const prev = historyRef.current.pop();
    ctx.putImageData(prev, 0, 0);
    setCanUndo(historyRef.current.length > 0);
    if (historyRef.current.length === 0) setHasInk(false);
  }

  function getPoint(e) {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * PAD_W,
      y: ((e.clientY - rect.top) / rect.height) * PAD_H,
    };
  }

  function onPointerDown(e) {
    e.currentTarget.setPointerCapture(e.pointerId);
    snapshotCanvas();
    drawingRef.current = true;
    const pt = getPoint(e);
    lastPtRef.current = pt;

    const ctx = canvasRef.current.getContext("2d");
    ctx.fillStyle = "#141412";
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
    ctx.fill();
    setHasInk(true);
  }

  function onPointerMove(e) {
    if (!drawingRef.current) return;
    const pt = getPoint(e);
    const prev = lastPtRef.current;
    const ctx = canvasRef.current.getContext("2d");
    ctx.strokeStyle = "#141412";
    ctx.lineWidth = 14;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    lastPtRef.current = pt;
  }

  function onPointerUp() {
    drawingRef.current = false;
    lastPtRef.current = null;
  }

  async function sendBlob(blob, filename = "input.png") {
    setLoading(true);
    setError("");
    setCopied(false);
    try {
      const form = new FormData();
      form.append("file", blob, filename);
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Server returned ${res.status}`);
      }
      const data = await res.json();
      setResult(data);
      setSelectedIdx(0);
    } catch (err) {
      setError(err.message || "Could not reach API at http://127.0.0.1:8000");
    } finally {
      setLoading(false);
    }
  }

  function scanDrawing() {
    const canvas = canvasRef.current;
    if (!canvas || !hasInk) return;
    canvas.toBlob((blob) => {
      if (blob) sendBlob(blob, "canvas.png");
    }, "image/png");
  }

  function handleFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Please select a PNG, JPG, or WebP image.");
      return;
    }
    sendBlob(file, file.name);
  }

  function copySequence() {
    if (!result?.sequence) return;
    navigator.clipboard.writeText(result.sequence).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    });
  }

  const activeDigit = result?.digits?.[selectedIdx] || null;
  const tagFontSize = result
    ? Math.max(12, Math.round(result.image_height * 0.045))
    : 14;
  const tagW = Math.round(tagFontSize * 1.45);
  const tagH = Math.round(tagFontSize * 1.25);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">ScanDigit</span>
          <span className="brand-sep">/</span>
          <span className="brand-sub">OpenCV · PyTorch 28×28 CNN</span>
        </div>
        <div className="status">
          <span
            className={`status-dot ${apiState.status === "ok" ? "ok" : apiState.status === "err" ? "err" : ""}`}
          />
          <span>
            {apiState.status === "checking" ? "connecting" : apiState.detail}
          </span>
        </div>
      </header>

      <main className="workspace">
        <section className="plate">
          <div className="plate-head">
            <span className="plate-label">Input &amp; Segmentation</span>
            <div className="tabs" role="tablist">
              <button
                className={`tab ${mode === "draw" ? "active" : ""}`}
                onClick={() => setMode("draw")}
              >
                Draw
              </button>
              <button
                className={`tab ${mode === "upload" ? "active" : ""}`}
                onClick={() => setMode("upload")}
              >
                Upload
              </button>
            </div>
          </div>

          <div className="capture-body">
            <div style={{ display: mode === "draw" ? "block" : "none" }}>
              <div className="pad-frame">
                {!hasInk && (
                  <span className="pad-hint">
                    Write separated digits (e.g. 4 8 2 1)
                  </span>
                )}
                <div className="pad-baseline" />
                <canvas
                  ref={canvasRef}
                  width={PAD_W}
                  height={PAD_H}
                  className="pad-canvas"
                  onPointerDown={onPointerDown}
                  onPointerMove={onPointerMove}
                  onPointerUp={onPointerUp}
                  onPointerLeave={onPointerUp}
                />
              </div>
              <div className="controls">
                <div className="btn-group">
                  <button
                    className="btn"
                    onClick={undoCanvas}
                    disabled={!canUndo || loading}
                  >
                    Undo
                  </button>
                  <button
                    className="btn"
                    onClick={resetCanvas}
                    disabled={!hasInk || loading}
                  >
                    Clear
                  </button>
                </div>
                <button
                  className="btn btn-primary"
                  onClick={scanDrawing}
                  disabled={!hasInk || loading}
                >
                  {loading ? "Scanning..." : "Scan digits"}
                </button>
              </div>
            </div>

            {mode === "upload" && (
              <div
                className={`dropzone ${dragActive ? "drag" : ""}`}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  handleFile(e.dataTransfer.files?.[0]);
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  hidden
                  onChange={(e) => {
                    handleFile(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                <div className="dropzone-title">
                  {loading
                    ? "Segmenting image..."
                    : "Drop a photo of handwritten numbers"}
                </div>
                <div className="dropzone-sub">
                  PNG / JPG / WebP · auto-polarity · adaptive threshold
                </div>
              </div>
            )}

            {error && <div className="error-bar">{error}</div>}
          </div>

          {result && (
            <div className="viewport-wrap">
              <div className="viewport-meta">
                <span className="plate-label">
                  Optical overlay ({result.digits.length}{" "}
                  {result.digits.length === 1 ? "box" : "boxes"})
                </span>
                <div className="tabs">
                  <button
                    className={`tab ${viewLayer === "original" ? "active" : ""}`}
                    onClick={() => setViewLayer("original")}
                  >
                    Original
                  </button>
                  <button
                    className={`tab ${viewLayer === "binary" ? "active" : ""}`}
                    onClick={() => setViewLayer("binary")}
                  >
                    Binary
                  </button>
                </div>
              </div>

              <div className="viewport-stage">
                <img
                  className="viewport-img"
                  src={
                    viewLayer === "original"
                      ? result.original_b64
                      : result.binary_b64
                  }
                  alt="Processed input"
                />
                <svg
                  className="viewport-svg"
                  viewBox={`0 0 ${result.image_width} ${result.image_height}`}
                  preserveAspectRatio="xMidYMid meet"
                >
                  {result.digits.map((d) => {
                    const isActive = d.index === selectedIdx;
                    const isLow = d.confidence < LOW_CONF;
                    const tagY = Math.max(0, d.bbox.y - tagH);
                    return (
                      <g
                        key={d.index}
                        className="bbox-group"
                        onClick={() => setSelectedIdx(d.index)}
                        onMouseEnter={() => setSelectedIdx(d.index)}
                      >
                        <rect
                          x={d.bbox.x}
                          y={d.bbox.y}
                          width={d.bbox.w}
                          height={d.bbox.h}
                          className={`bbox-rect ${isActive ? "active" : isLow ? "low" : ""}`}
                        />
                        <rect
                          x={d.bbox.x}
                          y={tagY}
                          width={tagW}
                          height={tagH}
                          className={`bbox-tag-bg ${isActive ? "active" : ""}`}
                        />
                        <text
                          x={d.bbox.x + tagW / 2}
                          y={tagY + tagH * 0.72}
                          fontSize={tagFontSize}
                          textAnchor="middle"
                          className="bbox-tag-text"
                        >
                          {d.digit}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
            </div>
          )}
        </section>

        <aside className="plate">
          <div className="plate-head">
            <span className="plate-label">Recognition Ledger</span>
            {result?.sequence && (
              <button className="btn btn-sm" onClick={copySequence}>
                {copied ? "Copied" : "Copy"}
              </button>
            )}
          </div>

          <div className="ledger-section">
            {!result ? (
              <div className="sequence-empty">
                Awaiting scan. Draw digits or drop a photo to inspect
                segmentation.
              </div>
            ) : result.digits.length === 0 ? (
              <div className="sequence-empty">
                No digits detected. Try higher contrast or slightly thicker
                strokes.
              </div>
            ) : (
              <>
                <div className="sequence-row">
                  <div className="sequence-value">{result.sequence}</div>
                </div>
                <div className="telemetry">
                  <span>{result.digits.length} digits</span>
                  <span>mean {(result.mean_confidence * 100).toFixed(1)}%</span>
                  <span>{result.latency_ms.toFixed(1)} ms</span>
                  <span>{result.preprocess_mode}</span>
                </div>
              </>
            )}
          </div>

          {result && result.digits.length > 0 && (
            <div className="ledger-section">
              <div className="plate-label">28×28 Tensor Crops (CNN Input)</div>
              <div className="strip">
                {result.digits.map((d) => {
                  const isActive = d.index === selectedIdx;
                  const isLow = d.confidence < LOW_CONF;
                  return (
                    <button
                      key={d.index}
                      className={`crop-card ${isActive ? "active" : ""} ${isLow ? "low" : ""}`}
                      onClick={() => setSelectedIdx(d.index)}
                    >
                      <img
                        src={d.crop_b64}
                        alt={`Digit ${d.index}`}
                        className="crop-img"
                      />
                      <span className="crop-cap">
                        <span className="crop-idx">[{d.index}]</span>
                        <strong>{d.digit}</strong>
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {activeDigit && (
            <div className="ledger-section">
              <div className="prob-header">
                <span className="prob-title">
                  [{activeDigit.index}] Softmax · pred {activeDigit.digit}
                </span>
                {activeDigit.confidence < LOW_CONF && (
                  <span className="prob-flag">low conf</span>
                )}
              </div>

              <div className="prob-list">
                {activeDigit.probs.map((prob, cls) => (
                  <div className="prob-row" key={cls}>
                    <span>{cls}</span>
                    <div className="prob-track">
                      <div
                        className={`prob-fill ${cls === activeDigit.digit ? "top" : ""}`}
                        style={{
                          width: `${Math.max(prob * 100, prob > 0.001 ? 1.2 : 0)}%`,
                        }}
                      />
                    </div>
                    <span className="prob-pct">{(prob * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>

              <div className="bbox-meta">
                bbox x={activeDigit.bbox.x} y={activeDigit.bbox.y} w=
                {activeDigit.bbox.w} h=
                {activeDigit.bbox.h} · top-3:{" "}
                {activeDigit.top3
                  .map((t) => `${t.digit}(${(t.prob * 100).toFixed(0)}%)`)
                  .join(" ")}
              </div>
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}
