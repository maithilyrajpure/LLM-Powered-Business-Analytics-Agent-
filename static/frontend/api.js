// Atelier AI - Shared API utilities
// When served by FastAPI (integrated mode), API is on the same origin.
// When opened standalone, falls back to localStorage setting.
const _sameOrigin = window.location.protocol !== 'file:';
const API_BASE = (_sameOrigin
  ? window.location.origin
  : (localStorage.getItem('api_base') || 'http://localhost:8000')
).replace(/\/$/, '');

function getToken() { return localStorage.getItem('token'); }
function getUser() { try { return JSON.parse(localStorage.getItem('user') || '{}'); } catch { return {}; } }

function requireAuth() {
  if (!getToken()) { window.location.href = '/login'; return false; }
  return true;
}

function logout() {
  localStorage.removeItem('token');
  localStorage.removeItem('user');
  window.location.href = '/login';
}

async function apiFetch(path, options = {}) {
  const token = getToken();
  const headers = { 'Content-Type': 'application/json', ...(token ? { 'Authorization': `Bearer ${token}` } : {}), ...(options.headers || {}) };
  const res = await fetch(`${API_BASE}/api/v1${path}`, { ...options, headers });
  if (res.status === 401) { logout(); throw new Error('Session expired'); }
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

async function apiUpload(path, formData) {
  const token = getToken();
  const headers = token ? { 'Authorization': `Bearer ${token}` } : {};
  const res = await fetch(`${API_BASE}/api/v1${path}`, { method: 'POST', headers, body: formData });
  if (res.status === 401) { logout(); throw new Error('Session expired'); }
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

// Fill user info in nav
function fillUserNav() {
  const user = getUser();
  const name = user.full_name || user.email || 'User';
  document.querySelectorAll('.user-name-display').forEach(el => el.textContent = name);
  document.querySelectorAll('.user-email-display').forEach(el => el.textContent = user.email || '');
}

// Page routing — uses clean URLs when integrated, .html when standalone
const PAGE_MAP = {
  login: '/login',
  register: '/register',
  dashboard: '/dashboard',
  datasets: '/datasets-page',
  analytics: '/analytics-page',
  chat: '/chat',
  insights: '/insights-page',
};

function navigate(page) {
  if (_sameOrigin && PAGE_MAP[page]) {
    window.location.href = PAGE_MAP[page];
  } else {
    window.location.href = page + '.html';
  }
}

// Format numbers
function fmt(n) {
  if (n == null) return '-';
  if (typeof n === 'number') {
    if (Math.abs(n) >= 1e6) return (n/1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return (n/1e3).toFixed(1) + 'k';
    return n.toLocaleString();
  }
  return String(n);
}

// Format date
function fmtDate(iso) {
  if (!iso) return '-';
  const d = new Date(iso);
  const diff = Date.now() - d.getTime();
  const mins = Math.floor(diff/60000);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins/60);
  if (hrs < 24) return `${hrs}h ago`;
  const days = Math.floor(hrs/24);
  if (days < 7) return `${days}d ago`;
  return d.toLocaleDateString();
}

// Toast notification
function showToast(msg, type = 'success') {
  const el = document.createElement('div');
  const color = type === 'error' ? 'bg-red-600' : type === 'warning' ? 'bg-amber-500' : 'bg-emerald-600';
  el.className = `fixed bottom-6 right-6 z-[9999] ${color} text-white px-5 py-3 rounded-xl shadow-2xl text-sm font-bold max-w-sm transition-all`;
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}
