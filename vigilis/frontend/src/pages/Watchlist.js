import React, { useState, useEffect } from 'react';
import { api } from '../api';

const RISK_COLORS = { low: '#22c55e', medium: '#f59e0b', high: '#f97316', critical: '#ef4444' };

export default function Watchlist() {
  const [entries, setEntries] = useState([]);
  const [showForm, setShowForm] = useState(false);
  const [form, setForm] = useState({ name: '', alias: '', description: '', risk_level: 'medium' });
  const [photo, setPhoto] = useState(null);
  const [photoPreview, setPhotoPreview] = useState(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  const load = () => api.getWatchlist().then(setEntries).catch(() => {});
  useEffect(() => { load(); }, []);

  const handlePhoto = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    setPhoto(f);
    setPhotoPreview(URL.createObjectURL(f));
  };

  const submit = async (e) => {
    e.preventDefault();
    if (!form.name) return setError('Name is required');
    if (!photo) return setError('Photo is required to enable face matching');
    setSaving(true); setError('');
    try {
      const result = await api.createWatchlistEntryWithPhoto(form, photo);
      if (result.detail) throw new Error(result.detail);
      setForm({ name: '', alias: '', description: '', risk_level: 'medium' });
      setPhoto(null); setPhotoPreview(null);
      setShowForm(false);
      load();
    } catch (err) { setError(err.message || 'Failed to add entry'); }
    finally { setSaving(false); }
  };

  const deactivate = async (id) => {
    await api.deleteWatchlistEntry(id);
    load();
  };

  const inputStyle = { background: '#0f172a', border: '1px solid #334155', borderRadius: 8, padding: '8px 12px', color: '#e2e8f0', width: '100%', fontSize: 14 };

  return (
    <div style={{ padding: 32 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 24 }}>
        <h1 style={{ fontSize: 24, fontWeight: 700 }}>Watchlist</h1>
        <button onClick={() => setShowForm(!showForm)}
          style={{ background: '#38bdf8', color: '#0f172a', border: 'none', borderRadius: 8, padding: '8px 20px', fontWeight: 600, cursor: 'pointer' }}>
          {showForm ? 'Cancel' : '+ Add Entry'}
        </button>
      </div>

      {showForm && (
        <form onSubmit={submit} style={{ background: '#1e293b', borderRadius: 12, padding: 20, marginBottom: 24 }}>
          <h2 style={{ fontSize: 16, fontWeight: 600, marginBottom: 16 }}>New Entry</h2>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, marginBottom: 12 }}>
            <div><label style={{ fontSize: 12, color: '#64748b', display: 'block', marginBottom: 4 }}>Name *</label>
              <input style={inputStyle} value={form.name} onChange={e => setForm({ ...form, name: e.target.value })} placeholder="Full name" /></div>
            <div><label style={{ fontSize: 12, color: '#64748b', display: 'block', marginBottom: 4 }}>Alias</label>
              <input style={inputStyle} value={form.alias} onChange={e => setForm({ ...form, alias: e.target.value })} placeholder="Alias" /></div>
          </div>
          <div style={{ marginBottom: 12 }}>
            <label style={{ fontSize: 12, color: '#64748b', display: 'block', marginBottom: 4 }}>Risk Level</label>
            <select style={inputStyle} value={form.risk_level} onChange={e => setForm({ ...form, risk_level: e.target.value })}>
              {['low', 'medium', 'high', 'critical'].map(r => <option key={r} value={r}>{r}</option>)}
            </select>
          </div>
          <div style={{ marginBottom: 12 }}>
            <label style={{ fontSize: 12, color: '#64748b', display: 'block', marginBottom: 4 }}>Description</label>
            <textarea style={{ ...inputStyle, minHeight: 80 }} value={form.description} onChange={e => setForm({ ...form, description: e.target.value })} />
          </div>
          <div style={{ marginBottom: 16 }}>
            <label style={{ fontSize: 12, color: '#64748b', display: 'block', marginBottom: 4 }}>Photo <span style={{ color: '#ef4444' }}>*</span> <span style={{ color: '#475569' }}>(used for face matching)</span></label>
            <input type="file" accept="image/*" onChange={handlePhoto} style={{ display: 'block', marginBottom: 8, color: '#94a3b8', fontSize: 13 }} />
            {photoPreview && <img src={photoPreview} alt="preview" style={{ width: 100, height: 100, objectFit: 'cover', borderRadius: 8, border: '2px solid #334155' }} />}
          </div>
          {error && <div style={{ color: '#ef4444', marginBottom: 12, fontSize: 14 }}>{error}</div>}
          <button type="submit" disabled={saving}
            style={{ background: '#38bdf8', color: '#0f172a', border: 'none', borderRadius: 8, padding: '8px 20px', fontWeight: 600, cursor: 'pointer' }}>
            {saving ? 'Saving…' : 'Add to Watchlist'}
          </button>
        </form>
      )}

      <div style={{ background: '#1e293b', borderRadius: 12, padding: 20 }}>
        {entries.length === 0
          ? <div style={{ color: '#64748b', textAlign: 'center', padding: 32 }}>Watchlist is empty</div>
          : <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 14 }}>
            <thead><tr style={{ color: '#64748b', textAlign: 'left' }}>
              {['Name', 'Alias', 'Risk', 'Added', ''].map(h => <th key={h} style={{ padding: '0 8px 12px 0' }}>{h}</th>)}
            </tr></thead>
            <tbody>{entries.map(e => (
              <tr key={e.id} style={{ borderTop: '1px solid #334155' }}>
                <td style={{ padding: '12px 8px 12px 0', fontWeight: 500 }}>{e.name}</td>
                <td style={{ padding: '12px 8px 12px 0', color: '#94a3b8' }}>{e.alias || '—'}</td>
                <td style={{ padding: '12px 8px 12px 0' }}>
                  <span style={{ background: RISK_COLORS[e.risk_level] + '22', color: RISK_COLORS[e.risk_level], padding: '2px 8px', borderRadius: 4, fontSize: 12 }}>
                    {e.risk_level}
                  </span>
                </td>
                <td style={{ padding: '12px 8px 12px 0', color: '#64748b' }}>{new Date(e.created_at).toLocaleDateString()}</td>
                <td style={{ padding: '12px 0' }}>
                  <button onClick={() => deactivate(e.id)}
                    style={{ background: 'transparent', border: '1px solid #ef4444', color: '#ef4444', borderRadius: 6, padding: '4px 10px', fontSize: 12, cursor: 'pointer' }}>
                    Remove
                  </button>
                </td>
              </tr>
            ))}</tbody>
          </table>}
      </div>
    </div>
  );
}
