import React, { useState } from 'react';
import { api } from '../api';

export default function Detection() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleFile = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
  };

  const detect = async () => {
    if (!file) return;
    setLoading(true);
    try { setResult(await api.recognizeFace(file)); }
    catch (e) { setResult({ error: e.message }); }
    finally { setLoading(false); }
  };

  return (
    <div style={{ padding: 32 }}>
      <h1 style={{ fontSize: 24, fontWeight: 700, marginBottom: 24 }}>Face Detection</h1>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24 }}>
        <div style={{ background: '#1e293b', borderRadius: 12, padding: 20 }}>
          <h2 style={{ fontSize: 16, fontWeight: 600, marginBottom: 16 }}>Upload Image</h2>
          <input type="file" accept="image/*" onChange={handleFile}
            style={{ display: 'block', marginBottom: 16, color: '#94a3b8', fontSize: 14 }} />
          {preview && <img src={preview} alt="preview" style={{ width: '100%', borderRadius: 8, marginBottom: 16 }} />}
          <button onClick={detect} disabled={!file || loading}
            style={{ background: '#38bdf8', color: '#0f172a', border: 'none', borderRadius: 8, padding: '10px 24px', fontWeight: 600, cursor: file ? 'pointer' : 'not-allowed', opacity: file ? 1 : 0.5 }}>
            {loading ? 'Processing…' : 'Detect Faces'}
          </button>
        </div>
        <div style={{ background: '#1e293b', borderRadius: 12, padding: 20 }}>
          <h2 style={{ fontSize: 16, fontWeight: 600, marginBottom: 16 }}>Results</h2>
          {!result && <div style={{ color: '#64748b', fontSize: 14 }}>Upload an image and click Detect</div>}
          {result?.error && <div style={{ color: '#ef4444' }}>Error: {result.error}</div>}
          {result && !result.error && (
            <div>
              {result.num_faces > 0
                ? <div style={{ marginBottom: 12, color: '#38bdf8', fontWeight: 600 }}>{result.num_faces} face(s) detected</div>
                : <div style={{ marginBottom: 12, color: '#f59e0b', fontWeight: 600 }}>No faces detected in image</div>
              }
              {result.matches?.map((m, i) => (
                <div key={i} style={{ background: '#0f172a', borderRadius: 8, padding: 12, marginBottom: 8 }}>
                  <div style={{ fontSize: 13, color: '#94a3b8', marginBottom: 6 }}>Face {i + 1} — detection confidence: <span style={{ color: '#38bdf8' }}>{(m.detection_confidence * 100).toFixed(1)}%</span></div>
                  {m.match ? (
                    <div style={{ padding: 10, background: '#14532d', borderRadius: 6, border: '2px solid #22c55e' }}>
                      <div style={{ color: '#4ade80', fontWeight: 700, fontSize: 15, marginBottom: 4 }}>✓ IDENTIFIED: {m.match.person_name.replace(/_/g, ' ')}</div>
                      <div style={{ fontSize: 13, color: '#86efac' }}>Confidence: {(m.match.confidence * 100).toFixed(1)}%</div>
                    </div>
                  ) : (
                    <div style={{ padding: 8, background: '#1e293b', borderRadius: 6, border: '1px solid #475569', color: '#64748b', fontSize: 13 }}>
                      No watchlist match
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
