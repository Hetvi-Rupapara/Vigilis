import React, { useState, useEffect } from 'react';
import { api } from '../api';

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  useEffect(() => {
    const load = () => api.getStats().then(setStats).catch(() => {});
    load();
    const interval = setInterval(load, 5000);
    return () => clearInterval(interval);
  }, []);

  const cards = [
    { label: 'Total Detections', value: stats?.total_detections ?? 0, sub: `+${stats?.recent_detections ?? 0} in 24h`, color: '#38bdf8' },
    { label: 'Total Alerts', value: stats?.total_alerts ?? 0, sub: `${stats?.unread_alerts ?? 0} unread`, color: '#f59e0b' },
    { label: 'Alerts (24h)', value: stats?.recent_alerts ?? 0, sub: '', color: '#ef4444' },
    { label: 'Top Suspects', value: stats?.top_suspects?.length ?? 0, sub: 'matched', color: '#a78bfa' },
  ];

  return (
    <div style={{ padding: 32 }}>
      <h1 style={{ fontSize: 24, fontWeight: 700, marginBottom: 24 }}>Dashboard</h1>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(180px,1fr))', gap: 16, marginBottom: 32 }}>
        {cards.map(c => (
          <div key={c.label} style={{ background: '#1e293b', borderRadius: 12, padding: 20 }}>
            <div style={{ fontSize: 12, color: '#64748b', textTransform: 'uppercase', letterSpacing: 1 }}>{c.label}</div>
            <div style={{ fontSize: 36, fontWeight: 700, color: c.color, margin: '8px 0 4px' }}>{c.value}</div>
            <div style={{ fontSize: 12, color: '#64748b' }}>{c.sub}</div>
          </div>
        ))}
      </div>
      <div style={{ background: '#1e293b', borderRadius: 12, padding: 20 }}>
        <h2 style={{ fontSize: 16, fontWeight: 600, marginBottom: 16 }}>Top Suspects</h2>
        {stats?.top_suspects?.length ? (
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 14 }}>
            <thead><tr style={{ color: '#64748b', textAlign: 'left' }}>
              <th style={{ paddingBottom: 8 }}>Name</th><th style={{ paddingBottom: 8 }}>Detections</th>
            </tr></thead>
            <tbody>{stats.top_suspects.map((s, i) => (
              <tr key={i} style={{ borderTop: '1px solid #334155' }}>
                <td style={{ padding: '10px 0' }}>{s.name}</td>
                <td style={{ padding: '10px 0', color: '#38bdf8' }}>{s.detection_count}</td>
              </tr>
            ))}</tbody>
          </table>
        ) : <div style={{ color: '#64748b', textAlign: 'center', padding: 32 }}>No data yet</div>}
      </div>
    </div>
  );
}
