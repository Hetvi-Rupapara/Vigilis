import React, { useState, useEffect } from 'react';
import Dashboard from './pages/Dashboard';
import Watchlist from './pages/Watchlist';
import Detection from './pages/Detection';
import Alerts from './pages/Alerts';
import { api } from './api';

const NAV = ['Dashboard', 'Detection', 'Watchlist', 'Alerts'];

const styles = {
  layout: { display: 'flex', minHeight: '100vh' },
  sidebar: { width: 220, background: '#1e293b', padding: '24px 0', display: 'flex', flexDirection: 'column' },
  logo: { padding: '0 20px 24px', borderBottom: '1px solid #334155' },
  logoText: { fontSize: 20, fontWeight: 700, color: '#38bdf8' },
  logoSub: { fontSize: 12, color: '#64748b', marginTop: 4 },
  nav: { padding: '16px 0', flex: 1 },
  navItem: (active) => ({
    display: 'block', padding: '10px 20px', cursor: 'pointer', fontSize: 14,
    color: active ? '#38bdf8' : '#94a3b8',
    background: active ? 'rgba(56,189,248,0.1)' : 'transparent',
    borderLeft: active ? '3px solid #38bdf8' : '3px solid transparent',
    transition: 'all 0.15s',
  }),
  status: { padding: '16px 20px', borderTop: '1px solid #334155' },
  dot: (ok) => ({ display: 'inline-block', width: 8, height: 8, borderRadius: '50%', background: ok ? '#22c55e' : '#ef4444', marginRight: 6 }),
  statusText: { fontSize: 12, color: '#64748b' },
  main: { flex: 1, overflow: 'auto' },
};

export default function App() {
  const [page, setPage] = useState('Dashboard');
  const [healthy, setHealthy] = useState(null);

  useEffect(() => {
    api.getHealth().then(d => setHealthy(d.status === 'healthy')).catch(() => setHealthy(false));
    const t = setInterval(() => {
      api.getHealth().then(d => setHealthy(d.status === 'healthy')).catch(() => setHealthy(false));
    }, 10000);
    return () => clearInterval(t);
  }, []);

  return (
    <div style={styles.layout}>
      <aside style={styles.sidebar}>
        <div style={styles.logo}>
          <div style={styles.logoText}>🎥 Vigilis</div>
          <div style={styles.logoSub}>CCTV Recognition</div>
        </div>
        <nav style={styles.nav}>
          {NAV.map(n => (
            <div key={n} style={styles.navItem(page === n)} onClick={() => setPage(n)}>{n}</div>
          ))}
        </nav>
        <div style={styles.status}>
          <span style={styles.dot(healthy)} />
          <span style={styles.statusText}>{healthy === null ? 'Connecting…' : healthy ? 'API Online' : 'API Offline'}</span>
        </div>
      </aside>
      <main style={styles.main}>
        {page === 'Dashboard' && <Dashboard />}
        {page === 'Detection' && <Detection />}
        {page === 'Watchlist' && <Watchlist />}
        {page === 'Alerts' && <Alerts />}
      </main>
    </div>
  );
}
