import React, { useState, useEffect } from 'react';
import { api } from '../api';

const SEV_COLORS = { low: '#22c55e', medium: '#f59e0b', high: '#f97316', critical: '#ef4444' };

export default function Alerts() {
  const [alerts, setAlerts] = useState([]);
  const [filter, setFilter] = useState('all');

  const load = () => {
    const params = filter === 'unread' ? 'is_read=false' : filter === 'read' ? 'is_read=true' : '';
    api.getAlerts(params).then(setAlerts).catch(() => {});
  };
  useEffect(() => { load(); }, [filter]);

  const markRead = async (id) => {
    await api.markAlertRead(id);
    load();
  };

  return (
    <div style={{ padding: 32 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 24 }}>
        <h1 style={{ fontSize: 24, fontWeight: 700 }}>Alerts</h1>
        <div style={{ display: 'flex', gap: 8 }}>
          {['all', 'unread', 'read'].map(f => (
            <button key={f} onClick={() => setFilter(f)}
              style={{ background: filter === f ? '#38bdf8' : '#1e293b', color: filter === f ? '#0f172a' : '#94a3b8', border: 'none', borderRadius: 8, padding: '6px 16px', fontSize: 13, cursor: 'pointer', fontWeight: filter === f ? 600 : 400 }}>
              {f.charAt(0).toUpperCase() + f.slice(1)}
            </button>
          ))}
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        {alerts.length === 0
          ? <div style={{ background: '#1e293b', borderRadius: 12, padding: 48, textAlign: 'center', color: '#64748b' }}>No alerts</div>
          : alerts.map(a => (
            <div key={a.id} style={{ background: '#1e293b', borderRadius: 12, padding: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center', opacity: a.is_read ? 0.6 : 1 }}>
              <div style={{ flex: 1 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                  <span style={{ background: SEV_COLORS[a.severity] + '22', color: SEV_COLORS[a.severity], padding: '2px 8px', borderRadius: 4, fontSize: 12, fontWeight: 600 }}>
                    {a.severity?.toUpperCase()}
                  </span>
                  {!a.is_read && <span style={{ background: '#38bdf822', color: '#38bdf8', padding: '2px 8px', borderRadius: 4, fontSize: 11 }}>NEW</span>}
                </div>
                <div style={{ fontSize: 14, marginBottom: 4 }}>{a.message}</div>
                <div style={{ fontSize: 12, color: '#64748b' }}>{new Date(a.created_at).toLocaleString()}</div>
              </div>
              {!a.is_read && (
                <button onClick={() => markRead(a.id)}
                  style={{ background: 'transparent', border: '1px solid #334155', color: '#94a3b8', borderRadius: 8, padding: '6px 14px', fontSize: 12, cursor: 'pointer', marginLeft: 16, whiteSpace: 'nowrap' }}>
                  Mark read
                </button>
              )}
            </div>
          ))}
      </div>
    </div>
  );
}
