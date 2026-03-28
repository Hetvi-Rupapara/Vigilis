const BASE = 'http://localhost:8000/api';

export const api = {
  getStats: () => fetch(`${BASE}/recognition/stats`).then(r => r.json()),
  getDetections: (params = '') => fetch(`${BASE}/recognition/detections?${params}`).then(r => r.json()),
  getAlerts: (params = '') => fetch(`${BASE}/recognition/alerts?${params}`).then(r => r.json()),
  markAlertRead: (id) => fetch(`${BASE}/recognition/alerts/${id}/read`, { method: 'PUT' }).then(r => r.json()),
  getWatchlist: () => fetch(`${BASE}/watchlist/`).then(r => r.json()),
  createWatchlistEntry: (data) => fetch(`${BASE}/watchlist/`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data)
  }).then(r => r.json()),
  createWatchlistEntryWithPhoto: (data, photoFile) => {
    const form = new FormData();
    form.append('name', data.name);
    form.append('alias', data.alias || '');
    form.append('description', data.description || '');
    form.append('risk_level', data.risk_level);
    form.append('photo', photoFile);
    return fetch(`${BASE}/watchlist/add-with-photo`, { method: 'POST', body: form }).then(r => r.json());
  },
  deleteWatchlistEntry: (id) => fetch(`${BASE}/watchlist/${id}?permanent=false`, { method: 'DELETE' }).then(r => r.json()),
  recognizeFace: (file) => {
    const form = new FormData();
    form.append('file', file);
    return fetch(`${BASE}/recognition/recognize`, { method: 'POST', body: form }).then(r => r.json());
  },
  getAnalytics: () => fetch(`${BASE}/analytics/summary`).then(r => r.json()),
  getHealth: () => fetch('http://localhost:8000/health').then(r => r.json()),
};
