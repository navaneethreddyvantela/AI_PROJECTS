import { useCallback, useEffect, useMemo, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { askResearch, openPdfPage } from './researchClient.js';
import {
  Activity, ArrowDownToLine, ArrowRight, AudioWaveform, Bot, Braces, BookOpen, FileText,
  Check, ChevronDown, CircleHelp, Clock3, Code2, Copy, Database,
  FileJson, FileSpreadsheet, Fingerprint, FlaskConical, History,
  Keyboard, KeyRound, LoaderCircle, LogOut, Menu, MessageSquareText,
  PanelLeftClose, Plus, RefreshCw, Search, Send, ShieldCheck, Sparkles,
  Trash2, WandSparkles, X, Zap,
} from 'lucide-react';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8001/api/v1').replace(/\/+$/, '');
const TOKEN_KEY = 'navaneethgpt_v10_access_token';
const USER_KEY = 'navaneethgpt_v10_user';

async function apiRequest(path, { method = 'GET', token, body, timeout = 60000 } = {}) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeout);
  const headers = { Accept: 'application/json' };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: controller.signal,
    });
    const contentType = response.headers.get('content-type') || '';
    const payload = contentType.includes('application/json') ? await response.json() : await response.text();
    if (!response.ok) {
      const detail = typeof payload === 'object' && payload !== null ? (payload.detail || JSON.stringify(payload)) : payload;
      throw new Error(`API ${response.status}: ${detail || response.statusText}`);
    }
    return payload;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('The request timed out. Check the backend and try again.');
    if (error instanceof TypeError) throw new Error(`Cannot reach the API at ${API_BASE_URL}. Is FastAPI running?`);
    throw error;
  } finally {
    window.clearTimeout(timer);
  }
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

async function exportHistory(format, token) {
  const response = await fetch(`${API_BASE_URL}/history/export?format=${format}`, {
    headers: { Authorization: `Bearer ${token}`, Accept: format === 'csv' ? 'text/csv' : 'application/json' },
  });
  if (!response.ok) {
    let detail = `API ${response.status}`;
    try { detail = (await response.json()).detail || detail; } catch { /* keep fallback */ }
    throw new Error(detail);
  }
  const blob = await response.blob();
  downloadBlob(blob, `navaneethgpt_history.${format}`);
}

function shiftCaesar(text, shift) {
  return [...text].map((char) => {
    const code = char.charCodeAt(0);
    if (code >= 65 && code <= 90) return String.fromCharCode(((code - 65 + shift) % 26) + 65);
    if (code >= 97 && code <= 122) return String.fromCharCode(((code - 97 + shift) % 26) + 97);
    return char;
  }).join('');
}

function transformText(text, operation) {
  if (!text) throw new Error('Enter some text first.');
  if (operation === 'Base64 decode') {
    try { return decodeURIComponent(escape(atob(text.replace(/\s/g, '')))); }
    catch { throw new Error('Input is not valid UTF-8 Base64 text.'); }
  }
  if (operation === 'Hexadecimal decode') {
    const compact = text.replace(/\s/g, '');
    if (!compact || compact.length % 2 || !/^[0-9a-f]+$/i.test(compact)) throw new Error('Enter an even-length hexadecimal string.');
    try { return new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(compact.match(/.{2}/g), (pair) => parseInt(pair, 16))); }
    catch { throw new Error('Hexadecimal input is not valid UTF-8 text.'); }
  }
  if (operation === 'URL decode') {
    try { return decodeURIComponent(text.replace(/\+/g, ' ')); }
    catch { throw new Error('The input contains invalid URL encoding.'); }
  }
  if (operation === 'ROT13 transform') return shiftCaesar(text, 13);
  if (operation.startsWith('QWERTY:')) {
    const direction = operation.endsWith('left') ? -1 : 1;
    const rows = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];
    const map = new Map();
    rows.forEach((row) => [...row].forEach((char, index) => {
      const next = row[index + direction];
      if (next) { map.set(char, next); map.set(char.toUpperCase(), next.toUpperCase()); }
    }));
    return [...text].map((char) => map.get(char) || char).join('');
  }
  throw new Error('Choose a supported transformation.');
}

const NAV_ITEMS = [
  { id: 'analyzer', label: 'AI Analyzer', icon: Sparkles, description: 'Understand unusual text' },
  { id: 'decoder', label: 'Decoder Lab', icon: FlaskConical, description: 'Run exact transformations' },
  { id: 'patterns', label: 'Pattern Explorer', icon: Keyboard, description: 'Inspect keyboard patterns' },
  { id: 'documents', label: 'PDF Knowledge Base', icon: BookOpen, description: 'Ask questions across your PDFs' },
  { id: 'history', label: 'History & Export', icon: History, description: 'Your saved analyses' },
];

function Brand({ compact = false }) {
  return <div className={`brand ${compact ? 'brand-compact' : ''}`}>
    <div className="brand-mark"><AudioWaveform size={21} strokeWidth={2.4} /></div>
    <div><strong>NavaneethGPT</strong><span>INTELLIGENCE WORKSPACE</span></div>
  </div>;
}

function AuthScreen({ onAuthenticated }) {
  const [mode, setMode] = useState('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  async function submit(event) {
    event.preventDefault(); setError(''); setNotice('');
    if (mode === 'register' && password !== confirm) { setError('Your passwords do not match.'); return; }
    setBusy(true);
    try {
      if (mode === 'register') {
        const result = await apiRequest('/auth/register', { method: 'POST', body: { username, password } });
        setNotice(result.message || 'Account created. Sign in to continue.');
        setMode('login'); setPassword(''); setConfirm('');
      } else {
        const result = await apiRequest('/auth/login', { method: 'POST', body: { username, password } });
        sessionStorage.setItem(TOKEN_KEY, result.access_token);
        sessionStorage.setItem(USER_KEY, JSON.stringify(result.user));
        onAuthenticated(result.access_token, result.user);
      }
    } catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }

  return <div className="auth-layout">
    <section className="auth-showcase">
      <Brand />
      <div className="showcase-copy">
        <div className="eyebrow"><span className="live-dot" /> V10.0 · AGENTIC RAG EXPERIENCE</div>
        <h1>Your keyboard.<br /><em>Decoded with intelligence.</em></h1>
        <p>Analyze strange text, explore deterministic decoders, and keep every discovery in one focused workspace.</p>
        <div className="showcase-grid">
          <div><Sparkles /><strong>AI analysis</strong><span>LLM-powered insights</span></div>
          <div><Braces /><strong>Decoder lab</strong><span>Precise transformations</span></div>
          <div><Database /><strong>Saved history</strong><span>Your records, your account</span></div>
        </div>
      </div>
      <div className="showcase-footer">BUILT WITH REACT · FASTAPI · SQLITE · GROQ</div>
    </section>
    <section className="auth-panel">
      <div className="auth-card">
        <div className="mobile-brand"><Brand /></div>
        <div className="auth-heading"><div className="eyebrow">YOUR PRIVATE WORKSPACE</div><h2>{mode === 'login' ? 'Welcome back' : 'Create your account'}</h2><p>{mode === 'login' ? 'Sign in to continue where you left off.' : 'Set up a local account to save your analyses.'}</p></div>
        <div className="auth-switch"><button className={mode === 'login' ? 'active' : ''} onClick={() => { setMode('login'); setError(''); setNotice(''); }}>Sign in</button><button className={mode === 'register' ? 'active' : ''} onClick={() => { setMode('register'); setError(''); setNotice(''); }}>Create account</button></div>
        <form onSubmit={submit} className="form-stack">
          <label>Username<input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="Enter your username" minLength={mode === 'register' ? 3 : 1} maxLength={24} autoComplete="username" required /></label>
          <label>Password<input type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder={mode === 'register' ? 'At least 8 characters' : 'Enter your password'} minLength={mode === 'register' ? 8 : 1} maxLength={256} autoComplete={mode === 'register' ? 'new-password' : 'current-password'} required /></label>
          {mode === 'register' && <label>Confirm password<input type="password" value={confirm} onChange={(e) => setConfirm(e.target.value)} placeholder="Re-enter your password" minLength={8} maxLength={256} autoComplete="new-password" required /></label>}
          {error && <div className="alert alert-error">{error}</div>}
          {notice && <div className="alert alert-success">{notice}</div>}
          <button className="button button-primary button-full" type="submit" disabled={busy}>{busy ? <LoaderCircle className="spin" size={17} /> : <ArrowRight size={17} />}{mode === 'login' ? 'Sign in to workspace' : 'Create account'}</button>
        </form>
        <div className="auth-security"><ShieldCheck size={16} /> Your password is verified by the backend and is never stored in the browser.</div>
      </div>
      <div className="auth-bottom">A local learning project · Do not expose the development server publicly</div>
    </section>
  </div>;
}

function App() {
  const [token, setToken] = useState(() => sessionStorage.getItem(TOKEN_KEY) || '');
  const [user, setUser] = useState(() => { try { return JSON.parse(sessionStorage.getItem(USER_KEY) || 'null'); } catch { return null; } });
  const [page, setPage] = useState('analyzer');
  const [health, setHealth] = useState(null);
  const [mobileNav, setMobileNav] = useState(false);
  const [toast, setToast] = useState('');
  const [authChecking, setAuthChecking] = useState(Boolean(token));

  const notify = useCallback((message) => { setToast(message); window.setTimeout(() => setToast(''), 3500); }, []);

  const logout = useCallback(async () => {
    try { if (token) await apiRequest('/auth/logout', { method: 'POST', token }); } catch { /* clear local session anyway */ }
    sessionStorage.removeItem(TOKEN_KEY); sessionStorage.removeItem(USER_KEY);
    setToken(''); setUser(null); setPage('analyzer');
  }, [token]);

  useEffect(() => {
    let alive = true;
    apiRequest('/health').then((data) => { if (alive) setHealth(data); }).catch(() => { if (alive) setHealth({ status: 'offline', groq_configured: false }); });
    return () => { alive = false; };
  }, []);

  useEffect(() => {
    if (!token) { setAuthChecking(false); return; }
    let alive = true;
    apiRequest('/auth/me', { token }).then((data) => {
      if (!alive) return;
      setUser(data); sessionStorage.setItem(USER_KEY, JSON.stringify(data));
    }).catch(() => {
      if (!alive) return;
      sessionStorage.removeItem(TOKEN_KEY); sessionStorage.removeItem(USER_KEY); setToken(''); setUser(null);
    }).finally(() => { if (alive) setAuthChecking(false); });
    return () => { alive = false; };
  }, [token]);

  const authenticated = (newToken, newUser) => { setToken(newToken); setUser(newUser); setAuthChecking(false); };
  const activeItem = NAV_ITEMS.find((item) => item.id === page) || NAV_ITEMS[0];

  if (authChecking) return <div className="loading-screen"><LoaderCircle className="spin" size={28} /><span>Restoring your workspace…</span></div>;
  if (!token || !user) return <AuthScreen onAuthenticated={authenticated} />;

  return <div className="app-shell">
    <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
      <div className="sidebar-top"><Brand compact /><button className="icon-button mobile-close" onClick={() => setMobileNav(false)} aria-label="Close menu"><X /></button></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav className="nav-list">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return <button key={item.id} className={`nav-item ${page === item.id ? 'selected' : ''}`} onClick={() => { setPage(item.id); setMobileNav(false); }}><Icon size={18} /><span>{item.label}</span>{page === item.id && <span className="nav-indicator" />}</button>;
        })}
      </nav>
      <div className="sidebar-spacer" />
      <div className="sidebar-status"><span className={`status-dot ${health?.status === 'ok' ? 'online' : ''}`} /><div><strong>{health?.status === 'ok' ? 'Backend connected' : 'Backend unavailable'}</strong><small>{health?.groq_configured ? `Groq · ${health.model}` : 'Check API connection'}</small></div><button className="icon-button subtle" title="Refresh status" onClick={() => apiRequest('/health').then(setHealth).catch(() => setHealth({ status: 'offline' }))}><RefreshCw size={15} /></button></div>
      <div className="sidebar-user"><div className="avatar">{(user.username || 'N').slice(0, 1).toUpperCase()}</div><div className="user-info"><strong>{user.username}</strong><small>Personal workspace</small></div><button className="icon-button subtle" onClick={logout} title="Sign out"><LogOut size={17} /></button></div>
      <div className="sidebar-version">NAVANEETHGPT <span>10.0.0</span></div>
    </aside>
    {mobileNav && <button className="nav-backdrop" onClick={() => setMobileNav(false)} aria-label="Close navigation" />}
    <main className="main-area">
      <header className="topbar"><div className="topbar-left"><button className="icon-button mobile-menu" onClick={() => setMobileNav(true)} aria-label="Open menu"><Menu /></button><div className="breadcrumbs"><span>Workspace</span><span className="breadcrumb-sep">/</span><strong>{activeItem.label}</strong></div></div><div className="topbar-right"><span className="secure-pill"><ShieldCheck size={14} /> PRIVATE SESSION</span><div className="top-avatar">{(user.username || 'N').slice(0, 1).toUpperCase()}</div></div></header>
      <section className="page-content">
        <div className="page-heading"><div><div className="eyebrow">NAVANEETHGPT / 10</div><h1>{page === 'analyzer' ? 'AI Analyzer' : page === 'decoder' ? 'Decoder Lab' : page === 'patterns' ? 'Pattern Explorer' : page === 'documents' ? 'PDF Knowledge Base' : 'History & Export'}</h1><p>{activeItem.description}. Your AI workspace, now powered by agentic retrieval and grounded document research.</p></div><div className="heading-badge"><span className="live-dot" /> V10.0 LIVE</div></div>
        {page === 'analyzer' && <Analyzer token={token} notify={notify} />}
        {page === 'decoder' && <Decoder token={token} notify={notify} />}
        {page === 'patterns' && <Patterns token={token} />}
        {page === 'documents' && <KnowledgeBase token={token} notify={notify} />}
        {page === 'history' && <HistoryPage token={token} notify={notify} />}
        <footer className="app-footer"><span>NavaneethGPT v10.0</span><span>React <i /> FastAPI <i /> LangGraph Agentic RAG <i /> SQLite</span></footer>
      </section>
    </main>
    {toast && <div className="toast"><Check size={16} />{toast}</div>}
  </div>;
}

function Analyzer({ token, notify }) {
  const [input, setInput] = useState('');
  const [playful, setPlayful] = useState(true);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  async function analyze(event) {
    event.preventDefault(); setError(''); setResult(null);
    if (!input.trim()) { setError('Enter some text before analyzing.'); return; }
    setBusy(true);
    try {
      const data = await apiRequest('/analyze', { method: 'POST', token, body: { input_text: input.trim(), playful_guess: playful }, timeout: 90000 });
      setResult(data); notify('Analysis completed and saved to your history.');
    } catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  return <div className="content-grid analyzer-grid">
    <section className="card input-card"><div className="card-kicker"><span className="kicker-icon purple"><Sparkles size={17} /></span><span>AI-POWERED INTERPRETATION</span><span className="model-chip">GROQ LLM</span></div><h2>What does your text tell us?</h2><p className="muted">Paste a strange message, keyboard typo, or text fragment. The model will assess what can—and cannot—be inferred.</p>
      <form onSubmit={analyze}><label className="field-label" htmlFor="analyze-input">INPUT TEXT <span>{input.length}/4000</span></label><textarea id="analyze-input" className="large-textarea" value={input} onChange={(e) => setInput(e.target.value.slice(0, 4000))} placeholder="Example: fjguh; wh;oiw;oihg;ioh…" maxLength={4000} rows={7} /><label className="check-row"><input type="checkbox" checked={playful} onChange={(e) => setPlayful(e.target.checked)} /><span className="custom-check"><Check size={13} /></span><span>Include a clearly labelled fictional guess</span><CircleHelp size={15} className="help-icon" title="Any playful guess is invented, not a genuine decoding." /></label>{error && <div className="alert alert-error">{error}</div>}<button className="button button-primary" type="submit" disabled={busy}>{busy ? <LoaderCircle className="spin" size={17} /> : <Sparkles size={17} />}{busy ? 'Analyzing with Groq…' : 'Analyze with AI'}<ArrowRight size={16} className="button-end" /></button></form>
    </section>
    <section className="card output-card"><div className="card-kicker"><span className="kicker-icon green"><AudioWaveform size={17} /></span><span>ANALYSIS OUTPUT</span><span className="output-state">{result ? 'RESULT READY' : 'AWAITING INPUT'}</span></div>{result ? <><div className="result-meta"><span><Check size={14} /> Saved to account history</span><small>#{result.id}</small></div><div className="markdown-result"><ReactMarkdown remarkPlugins={[remarkGfm]}>{result.result_text}</ReactMarkdown></div><button className="button button-ghost button-small" onClick={() => navigator.clipboard.writeText(result.result_text)}><Copy size={15} /> Copy result</button></> : <div className="empty-output"><div className="empty-orbit"><Bot size={35} /></div><h3>Your analysis will appear here</h3><p>Submit a message to receive an AI assessment. Results are automatically saved to your personal history.</p><div className="output-features"><span><ShieldCheck size={14} /> Grounded assessment</span><span><Database size={14} /> Auto-saved</span></div></div>}</section>
    <section className="note-banner"><div className="note-icon"><Fingerprint size={18} /></div><div><strong>Important: analysis is not decryption</strong><p>Random characters have no recoverable meaning without a known cipher, encoding, keyboard mapping, or labelled examples. Fictional guesses are always marked as invented.</p></div></section>
  </div>;
}

function Decoder({ token, notify }) {
  const [input, setInput] = useState('');
  const [operation, setOperation] = useState('Base64 decode');
  const [output, setOutput] = useState('');
  const [error, setError] = useState('');
  const [shifts, setShifts] = useState(null);
  const [busy, setBusy] = useState(false);
  async function runTransform(event) {
    event.preventDefault(); setError(''); setOutput(''); setShifts(null);
    try {
      const decoded = transformText(input, operation); setOutput(decoded); setBusy(true);
      await apiRequest('/history', { method: 'POST', token, body: { analysis_type: operation, input_text: input, result_text: decoded } });
      notify('Transformation saved to your history.');
    } catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  async function runShifts() {
    setError(''); setShifts(null);
    if (!input.trim()) { setError('Enter text to explore Caesar shifts.'); return; }
    const rows = Array.from({ length: 25 }, (_, index) => ({ shift: index + 1, output: shiftCaesar(input, index + 1) }));
    setShifts(rows);
    try { await apiRequest('/history', { method: 'POST', token, body: { analysis_type: 'Caesar shifts', input_text: input, result_text: JSON.stringify(rows, null, 2) } }); notify('Caesar results saved to history.'); }
    catch (err) { setError(err.message); }
  }
  return <div className="content-grid two-column-grid"><section className="card"><div className="card-kicker"><span className="kicker-icon amber"><FlaskConical size={17} /></span><span>DETERMINISTIC TOOLS</span></div><h2>Run a known transformation</h2><p className="muted">These tools perform the selected operation exactly. They do not infer or invent a decoding rule.</p><form onSubmit={runTransform} className="form-stack"><label className="field-label" htmlFor="decoder-input">TEXT TO TRANSFORM</label><textarea id="decoder-input" className="large-textarea compact-textarea" rows={5} value={input} onChange={(e) => setInput(e.target.value)} placeholder="Paste encoded or transformed text…" maxLength={4000} /><label className="field-label" htmlFor="operation-select">TRANSFORMATION</label><select id="operation-select" className="select-control" value={operation} onChange={(e) => setOperation(e.target.value)}>{['Base64 decode', 'Hexadecimal decode', 'URL decode', 'ROT13 transform', 'QWERTY: key typed one position left', 'QWERTY: key typed one position right'].map((item) => <option key={item}>{item}</option>)}</select>{error && <div className="alert alert-error">{error}</div>}<button className="button button-primary" disabled={busy}>{busy ? <LoaderCircle className="spin" size={17} /> : <Zap size={17} />}Run transformation</button></form>{output !== '' && <div className="decoded-result"><div className="result-meta"><span><Check size={14} /> Transformation complete</span><button className="icon-button subtle" title="Copy output" onClick={() => navigator.clipboard.writeText(output)}><Copy size={15} /></button></div><pre>{output}</pre></div>}</section><section className="card"><div className="card-kicker"><span className="kicker-icon blue"><Braces size={17} /></span><span>CAESAR CIPHER EXPLORER</span></div><h2>Try every letter shift</h2><p className="muted">Generate all 25 Caesar shifts and inspect the outputs side by side.</p><label className="field-label" htmlFor="caesar-input">SOURCE TEXT</label><input id="caesar-input" className="text-control" value={input} onChange={(e) => { setInput(e.target.value); setShifts(null); }} placeholder="e.g. khoor" />{error && <div className="alert alert-error">{error}</div>}<button className="button button-secondary full-gap" onClick={runShifts}><RefreshCw size={16} /> Show all 25 shifts</button>{shifts && <div className="shift-list">{shifts.map((row) => <div className="shift-row" key={row.shift}><span>SHIFT {String(row.shift).padStart(2, '0')}</span><code>{row.output}</code><button className="icon-button subtle" onClick={() => navigator.clipboard.writeText(row.output)} title="Copy shift"><Copy size={14} /></button></div>)}</div>}</section></div>;
}

function Patterns({ token }) {
  const [input, setInput] = useState(''); const [report, setReport] = useState(null); const [error, setError] = useState(''); const [busy, setBusy] = useState(false);
  async function inspect(event) {
    event.preventDefault(); setError(''); setReport(null);
    if (!input.trim()) { setError('Enter some text first.'); return; }
    setBusy(true);
    try { const data = await apiRequest('/patterns', { method: 'POST', token, body: { input_text: input.trim(), playful_guess: false } }); setReport(data.report); }
    catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  return <div className="content-grid"><section className="card"><div className="card-kicker"><span className="kicker-icon blue"><Keyboard size={17} /></span><span>LOCAL PATTERN INSPECTION</span></div><h2>Explore the structure of your input</h2><p className="muted">Character counts, repeated runs, keyboard-row frequency, and simple sequence detection run locally on the backend.</p><form onSubmit={inspect}><label className="field-label" htmlFor="pattern-input">TEXT TO INSPECT</label><textarea id="pattern-input" className="large-textarea compact-textarea" rows={4} value={input} onChange={(e) => setInput(e.target.value)} placeholder="Enter keyboard text…" />{error && <div className="alert alert-error">{error}</div>}<button className="button button-primary" disabled={busy}>{busy ? <LoaderCircle className="spin" size={17} /> : <Activity size={17} />}Inspect patterns</button></form></section>{report && <section className="pattern-results"><div className="metric-grid">{[['Characters', report.characters], ['Letters', report.letters], ['Digits', report.digits], ['Symbols', report.symbols]].map(([label, value]) => <div className="metric-card" key={label}><span>{label}</span><strong>{value}</strong></div>)}</div><div className="card report-card"><div className="card-kicker"><span className="kicker-icon green"><Check size={17} /></span><span>CLASSIFICATION</span></div><h3>{report.classification}</h3><div className="report-grid"><div><span>Spaces</span><strong>{report.spaces}</strong></div><div><span>Unique ratio</span><strong>{report.unique_ratio}</strong></div><div><span>Repeated runs</span><strong>{report.repeated_runs?.length || 0}</strong></div><div><span>Keyboard sequences</span><strong>{report.keyboard_sequences?.length || 0}</strong></div></div>{report.repeated_runs?.length > 0 && <div className="report-section"><h4>Repeated character runs</h4><div className="tag-list">{report.repeated_runs.map((value, index) => <code key={`${value}-${index}`}>{value}</code>)}</div></div>}{report.keyboard_sequences?.length > 0 && <div className="report-section"><h4>Recognized sequences</h4><div className="tag-list">{report.keyboard_sequences.map((value) => <code key={value}>{value}</code>)}</div></div>}<div className="report-section"><h4>Keyboard row frequency</h4>{Object.entries(report.keyboard_row_counts || {}).map(([label, count]) => <div className="bar-row" key={label}><span>{label}</span><div className="bar-track"><div className="bar-fill" style={{ width: `${Math.min(100, (count / Math.max(report.letters, 1)) * 100)}%` }} /></div><strong>{count}</strong></div>)}</div><div className="report-section"><h4>Most common characters</h4><div className="tag-list">{(report.most_common || []).map(([char, count], index) => <code key={`${char}-${index}`}>{char === ' ' ? 'space' : char} · {count}</code>)}</div></div></div></section>}</div>;
}

function HistoryPage({ token, notify }) {
  const [history, setHistory] = useState([]); const [busy, setBusy] = useState(true); const [error, setError] = useState(''); const [limit, setLimit] = useState(50); const [actionBusy, setActionBusy] = useState(false);
  const load = useCallback(async () => { setBusy(true); setError(''); try { setHistory(await apiRequest(`/history?limit=${limit}`, { token })); } catch (err) { setError(err.message); } finally { setBusy(false); } }, [token, limit]);
  useEffect(() => { load(); }, [load]);
  async function removeOne(id) { if (!window.confirm('Delete this saved analysis?')) return; try { await apiRequest(`/history/${id}`, { method: 'DELETE', token }); setHistory((items) => items.filter((item) => item.id !== id)); notify('Analysis deleted.'); } catch (err) { setError(err.message); } }
  async function clearAll() { if (!window.confirm('Permanently delete all of your saved analyses?')) return; setActionBusy(true); try { const data = await apiRequest('/history', { method: 'DELETE', token }); setHistory([]); notify(data.message); } catch (err) { setError(err.message); } finally { setActionBusy(false); } }
  async function exportAs(format) { setActionBusy(true); try { await exportHistory(format, token); notify(`${format.toUpperCase()} export downloaded.`); } catch (err) { setError(err.message); } finally { setActionBusy(false); } }
  return <div className="content-grid"><section className="card history-card"><div className="history-toolbar"><div><div className="card-kicker"><span className="kicker-icon purple"><History size={17} /></span><span>PERSONAL ACTIVITY LOG</span></div><h2>Your saved analyses</h2><p className="muted">Records are retrieved from SQLite through your authenticated account.</p></div><button className="button button-ghost button-small" onClick={load} disabled={busy}><RefreshCw size={15} className={busy ? 'spin' : ''} /> Refresh</button></div><div className="history-actions"><label className="limit-control">Show <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}><option value={20}>20</option><option value={50}>50</option><option value={100}>100</option><option value={200}>200</option></select> records</label><div className="export-buttons"><button className="button button-ghost button-small" onClick={() => exportAs('json')} disabled={actionBusy}><FileJson size={15} /> JSON</button><button className="button button-ghost button-small" onClick={() => exportAs('csv')} disabled={actionBusy}><FileSpreadsheet size={15} /> CSV</button></div></div>{error && <div className="alert alert-error">{error}</div>}{busy ? <div className="loading-inline"><LoaderCircle className="spin" /> Loading your history…</div> : history.length === 0 ? <div className="empty-state"><div className="empty-orbit"><History size={30} /></div><h3>No saved analyses yet</h3><p>Use AI Analyzer, Decoder Lab, or Pattern Explorer to create your first record.</p></div> : <><div className="history-count">Showing {history.length} record(s)</div><div className="history-list">{history.map((item) => <article className="history-item" key={item.id}><div className="history-item-icon"><MessageSquareText size={17} /></div><div className="history-item-body"><div className="history-item-top"><strong>{item.analysis_type}</strong><span>#{item.id} · {new Date(item.created_at).toLocaleString()}</span></div><div className="history-input"><small>INPUT</small><code>{item.input_text}</code></div><details><summary>View result</summary><div className="markdown-result history-result"><ReactMarkdown remarkPlugins={[remarkGfm]}>{item.result_text}</ReactMarkdown></div></details></div><button className="icon-button delete-button" onClick={() => removeOne(item.id)} title="Delete analysis"><Trash2 size={16} /></button></article>)}</div><div className="history-danger"><div><strong>Clear account history</strong><span>This permanently deletes all saved analyses for your account.</span></div><button className="button button-danger button-small" onClick={clearAll} disabled={actionBusy}><Trash2 size={14} /> Clear all</button></div></>}</section></div>;
}


function KnowledgeBase({ token, notify }) {
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState(null);
  const [file, setFile] = useState(null);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState(null);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState('');
  const [embeddingBackend, setEmbeddingBackend] = useState('Checking…');
  const [ocrState, setOcrState] = useState('Checking…');
  const [mode, setMode] = useState('qa');
  const [conversationId, setConversationId] = useState(() => crypto.randomUUID());
  const [turns, setTurns] = useState([]);
  const [expected, setExpected] = useState('');
  const [evaluation, setEvaluation] = useState(null);
  const [progress, setProgress] = useState('');
  const [streamText, setStreamText] = useState('');
  const loadEvaluation = useCallback(async () => {
    try { setEvaluation(await apiRequest('/documents/evaluation', { token })); } catch { /* optional dashboard */ }
  }, [token]);
  function newConversation() {
    setConversationId(crypto.randomUUID());
    setTurns([]); setAnswer(null); setStreamText(''); setQuestion('');
  }
  async function openSource(source) {
    try { await openPdfPage(API_BASE_URL, token, source); }
    catch (err) { setError(err.message); }
  }


  const loadDocuments = useCallback(async () => {
    setLoadingDocs(true);
    setError('');
    try {
      const rows = await apiRequest('/documents', { token });
      setDocuments(rows);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingDocs(false);
    }
  }, [token]);

  useEffect(() => {
    loadDocuments();
    loadEvaluation();
    apiRequest('/health').then((data) => {
      setEmbeddingBackend(data.embedding_backend || 'unknown');
      setOcrState(data.ocr_available ? 'Available' : data.ocr_enabled ? 'Setup required' : 'Disabled');
    }).catch(() => { setEmbeddingBackend('unavailable'); setOcrState('Unavailable'); });
  }, [loadDocuments, loadEvaluation]);

  function toggleDocument(documentId) {
    newConversation();
    setSelectedDocIds((current) => {
      if (current === null) return documents.filter((item) => item.id !== documentId).map((item) => item.id);
      const next = current.includes(documentId)
        ? current.filter((id) => id !== documentId)
        : [...current, documentId];
      return next.length === documents.length ? null : next;
    });
  }

  async function uploadPdf(event) {
    event.preventDefault();
    setError('');
    if (!file) { setError('Choose a PDF file first.'); return; }
    if (!file.name.toLowerCase().endsWith('.pdf')) { setError('Only PDF files are supported.'); return; }
    const form = new FormData();
    form.append('file', file);
    setUploading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/documents/upload`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}`, Accept: 'application/json' },
        body: form,
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `Upload failed with HTTP ${response.status}.`);
      setFile(null);
      const picker = document.getElementById('rag-pdf-file');
      if (picker) picker.value = '';
      await loadDocuments();
      const health = await apiRequest('/health');
      setEmbeddingBackend(health.embedding_backend || 'unknown');
      setSelectedDocIds(null);
      newConversation();
      notify(`Indexed ${payload.file_name} into ${payload.chunk_count} searchable chunks.`);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  async function askQuestion(event) {
    event.preventDefault();
    setError('');
    setAnswer(null);
    setStreamText('');
    setProgress('Starting research…');
    if (!question.trim() && mode !== 'summary') { setError('Enter a question about your PDFs.'); return; }
    if (!documents.length) { setError('Upload a PDF before asking a question.'); return; }
    if (selectedDocIds !== null && selectedDocIds.length === 0) {
      setError('Select at least one PDF, or choose all documents.');
      return;
    }
    setAsking(true);
    try {
      const submitted = question.trim() || 'Summarize the key points.';
      const result = await askResearch(API_BASE_URL, token, {
        question: submitted, document_ids: selectedDocIds, top_k: mode === 'qa' ? 6 : 10,
        mode, conversation_id: conversationId, expected_answer: expected.trim() || null,
      }, (event) => {
        if (event.type === 'progress') setProgress(event.message);
        if (event.type === 'answer_delta') setStreamText((old) => old + event.text);
      });
      setAnswer(result);
      setStreamText('');
      if (mode === 'qa') setTurns((old) => [...old.slice(-4), { question: submitted, answer: result.answer, status: result.grounding_status }]);
      await loadEvaluation();
      notify('Answer saved to your account history.');
    } catch (err) {
      setError(err.message);
    } finally {
      setAsking(false);
    }
  }

  async function deleteDocument(documentId, fileName) {
    if (!window.confirm(`Delete ${fileName} and its indexed chunks?`)) return;
    setError('');
    try {
      await apiRequest(`/documents/${documentId}`, { method: 'DELETE', token });
      setDocuments((rows) => rows.filter((row) => row.id !== documentId));
      setSelectedDocIds((current) => current === null ? null : current.filter((id) => id !== documentId));
      newConversation();
      notify('PDF and its vector-index entries were deleted.');
    } catch (err) {
      setError(err.message);
    }
  }

  const allSelected = selectedDocIds === null;
  const selectedCount = allSelected ? documents.length : selectedDocIds.length;

  return <div className="rag-layout">
    <section className="card rag-intro-card">
      <div className="card-kicker"><span className="kicker-icon purple"><BookOpen size={17} /></span><span>RETRIEVAL-AUGMENTED GENERATION</span><span className="model-chip">LOCAL QDRANT</span></div>
      <h2>Chat with your documents</h2>
      <p className="muted">Research your PDFs with conversational Q&A, balanced multi-document comparison and grounded summaries. Every factual answer is checked against its source passages.</p>
      <div className="rag-flow"><span>Question plan</span><ArrowRight size={14} /><span>Dense + BM25</span><ArrowRight size={14} /><span>RRF fusion</span><ArrowRight size={14} /><span>FlashRank</span><ArrowRight size={14} /><span>Verify + answer</span></div>
      <div className="rag-engine-status">Embedding engine: <strong>{embeddingBackend}</strong><span> · OCR: <strong>{ocrState}</strong></span>{embeddingBackend === 'feature_hash' && <span> · lexical fallback; optional FastEmbed enables neural dense embeddings.</span>}</div>
    </section>

    <section className="card rag-upload-card">
      <div className="card-kicker"><span className="kicker-icon blue"><FileText size={17} /></span><span>DOCUMENT INGESTION</span></div>
      <h2>Upload a PDF</h2>
      <p className="muted">One PDF at a time · Maximum 20 MB and 200 pages. Password-protected PDFs are unsupported. Scanned PDFs require optional local OCR.</p>
      <form onSubmit={uploadPdf} className="rag-upload-form">
        <input id="rag-pdf-file" className="rag-file-input" type="file" accept="application/pdf,.pdf" onChange={(event) => setFile(event.target.files?.[0] || null)} />
        <button className="button button-primary" type="submit" disabled={uploading || asking || !file}>{uploading ? <LoaderCircle className="spin" size={17} /> : <ArrowDownToLine size={17} />}{uploading ? 'Extracting, embedding and indexing…' : 'Upload and index PDF'}</button>
      </form>
      {uploading && <div className="rag-progress-note">If FastEmbed is installed, the first upload may download its multilingual model. Otherwise the built-in local feature-hash fallback is used for dense retrieval.</div>}
    </section>

    <section className="card rag-documents-card">
      <div className="rag-section-heading"><div><div className="card-kicker"><span className="kicker-icon green"><Database size={17} /></span><span>YOUR PRIVATE KNOWLEDGE BASE</span></div><h2>Indexed documents <span className="rag-count">{documents.length}</span></h2></div><button className="button button-ghost button-small" onClick={loadDocuments} disabled={loadingDocs}><RefreshCw size={15} className={loadingDocs ? 'spin' : ''} /> Refresh</button></div>
      {loadingDocs ? <div className="loading-inline"><LoaderCircle className="spin" /> Loading documents…</div> : documents.length === 0 ? <div className="empty-state rag-empty"><div className="empty-orbit"><FileText size={29} /></div><h3>No PDFs indexed yet</h3><p>Upload your first PDF to create a searchable document collection.</p></div> : <>
        <div className="rag-select-all"><label><input type="checkbox" checked={allSelected} disabled={asking} onChange={() => { newConversation(); setSelectedDocIds(allSelected ? [] : null); }} /> Use all documents</label><span>{selectedCount} selected</span></div>
        <div className="rag-document-list">{documents.map((item) => {
          const checked = allSelected || selectedDocIds.includes(item.id);
          return <article className="rag-document-item" key={item.id}>
            <input aria-label={`Include ${item.file_name}`} type="checkbox" checked={checked} disabled={asking} onChange={() => toggleDocument(item.id)} />
            <div className="rag-document-icon"><FileText size={18} /></div>
            <div className="rag-document-info"><strong>{item.file_name}</strong><span>{item.page_count} pages · {item.chunk_count} chunks · {(item.file_size / 1024).toFixed(0)} KB</span><small>{new Date(item.created_at).toLocaleString()}</small></div>
            <button className="icon-button delete-button" title="Delete PDF" disabled={asking || uploading} onClick={() => deleteDocument(item.id, item.file_name)}><Trash2 size={16} /></button>
          </article>;
        })}</div>
      </>}
    </section>

    <section className="card rag-chat-card">
      <div className="card-kicker"><span className="kicker-icon purple"><MessageSquareText size={17} /></span><span>GROUNDED DOCUMENT Q&A</span></div>
      <h2>Research workspace</h2>
      <p className="muted">Answers are based on retrieved PDF passages. Each citation points to the source file and page number.</p>
      <div className="research-toolbar">
        <div className="research-modes" role="group" aria-label="Research mode">
          {[['qa','Q&A'],['compare','Compare PDFs'],['summary','Summarize']].map(([value,label]) => <button key={value} type="button" className={'button button-small ' + (mode === value ? 'button-primary' : 'button-ghost')} disabled={asking} onClick={() => { setMode(value); setAnswer(null); setStreamText(''); }}>{label}</button>)}
        </div>
        <button className="button button-ghost button-small" disabled={asking} onClick={newConversation}><Plus size={15}/> New conversation</button>
      </div>
      {mode === 'compare' && <p className="muted">Select 2–5 PDFs. Evidence is retrieved separately for each document.</p>}
      {mode === 'summary' && <p className="muted">Select 1–5 PDFs. Summaries cover sampled passages, not necessarily the whole document.</p>}
      {mode === 'qa' && turns.length > 0 && <details className="research-conversation" open><summary>Conversation · {turns.length} recent turns</summary>{turns.map((turn,index) => <div className="research-turn" key={index}><strong>{turn.question}</strong><p>{turn.answer}</p><small>{turn.status.replaceAll('_',' ')}</small></div>)}</details>}
      <form onSubmit={askQuestion} className="form-stack">
        <label className="field-label" htmlFor="rag-question">YOUR QUESTION</label>
        <textarea id="rag-question" className="large-textarea compact-textarea" rows={4} maxLength={2000} value={question} onChange={(event) => setQuestion(event.target.value)} disabled={asking} placeholder={mode === "compare" ? "What do these documents agree or disagree on?" : mode === "summary" ? "Optional: specify a topic to summarize" : "Ask a question or a follow-up…"} />
        <details className="research-benchmark"><summary>Optional answer benchmark</summary><label className="field-label" htmlFor="expected-answer">EXPECTED ANSWER (not sent to the AI)</label><input id="expected-answer" className="research-input" maxLength={500} value={expected} onChange={e=>setExpected(e.target.value)} disabled={asking} placeholder="e.g. INR 4,800" /></details>
        {error && <div className="alert alert-error">{error}</div>}
        <button className="button button-primary" type="submit" disabled={asking || uploading || !documents.length}>{asking ? <LoaderCircle className="spin" size={17} /> : <Send size={17} />}{asking ? 'Researching and validating…' : mode === 'compare' ? 'Compare PDFs' : mode === 'summary' ? 'Summarize PDFs' : 'Ask my PDFs'}</button>
      </form>
      {asking && <div className="rag-progress-note" role="status">{progress}</div>}
      {asking && streamText && <div className="markdown-result research-stream" aria-live="polite">{streamText}</div>}
      {answer && <div className="rag-answer-panel">
        <div className="result-meta"><span><Check size={14} /> Answer saved to history · #{answer.history_id}</span><small>{answer.retrieved_count} passages retrieved</small></div>
        {answer.resolved_question && answer.resolved_question !== question.trim() && <p className="muted">Resolved question: {answer.resolved_question}</p>}
        {answer.scope_note && <p className="rag-progress-note">{answer.scope_note}</p>}
        <div className="markdown-result"><ReactMarkdown remarkPlugins={[remarkGfm]} components={{ a: ({href,children}) => {
          const source = answer.sources?.find(s => href === '#citation-' + s.reference.slice(1,-1));
          return source ? <button className="citation-link" type="button" onClick={() => openSource(source)}>{children}</button> : <span>{children}</span>;
        } }}>{answer.answer.replace(/\[(S[1-9][0-9]*)\]/g, '[$1](#citation-$1)')}</ReactMarkdown></div>
        {answer.expected_match !== null && answer.expected_match !== undefined && <p className="muted">Expected-answer match: {answer.expected_match ? 'Passed' : 'Not matched'}</p>}
        {answer.workflow?.length > 0 && <section className="agent-workflow-panel">
          <div className="rag-section-heading"><div><div className="card-kicker"><span className="kicker-icon purple"><Sparkles size={16} /></span><span>AGENTIC WORKFLOW TRACE</span></div><h3>How this answer was produced</h3></div><span className={`grounding-pill ${answer.grounding_status === 'verified_supported' ? 'grounding-good' : 'grounding-caution'}`}>{(answer.grounding_status || 'unknown').replaceAll('_', ' ')}</span></div>
          <div className="agent-workflow-list">{answer.workflow.map((step, index) => <article className="agent-workflow-step" key={`${step.step}-${index}`}><span className="agent-step-number">{index + 1}</span><div><strong>{step.step}</strong><p>{step.detail}</p></div><span className={`agent-step-status status-${String(step.status || '').replaceAll('_', '-')}`}>{String(step.status || 'done').replaceAll('_', ' ')}</span></article>)}</div>
          {answer.metrics && <div className="agent-metrics-grid">
            <div><span>Dense hits</span><strong>{answer.metrics.dense_hits ?? 0}</strong></div>
            <div><span>BM25 hits</span><strong>{answer.metrics.bm25_hits ?? 0}</strong></div>
            <div><span>Hybrid candidates</span><strong>{answer.metrics.hybrid_candidates ?? 0}</strong></div>
            <div><span>Reranker</span><strong>{answer.metrics.reranker || 'Not reported'}</strong></div>
          </div>}
          {answer.query_variants?.length > 1 && <details className="agent-query-details"><summary>View search queries used</summary><ul>{answer.query_variants.map((query, index) => <li key={`${query}-${index}`}>{query}</li>)}</ul></details>}
        </section>}
        {answer.sources?.length > 0 && <div className="rag-sources"><h3><BookOpen size={16} /> Sources</h3>{answer.sources.map((source) => <article className="rag-source-item" key={`${source.reference}-${source.document_id}-${source.page_number}`}><div><strong>{source.reference} · {source.file_name}</strong><span>Page {source.page_number} · Score {source.score} · {(source.retrieval_methods || []).join(' + ')}</span></div><p>{source.excerpt}</p><button className="button button-ghost button-small" onClick={() => openSource(source)}><FileText size={15}/> Open page {source.page_number}</button></article>)}</div>}
      </div>}
    </section>

    <section className="card research-evaluation">
      <div className="rag-section-heading"><div><h2>RAG evaluation</h2><p className="muted">Your recorded research runs. Verification and expected-text matching are not independent accuracy guarantees.</p></div><button className="button button-ghost button-small" onClick={loadEvaluation}><RefreshCw size={15}/> Refresh</button></div>
      {evaluation ? <><div className="agent-metrics-grid">{[['Runs',evaluation.stats.total],['Verified',evaluation.stats.verified],['Withheld',evaluation.stats.withheld],['Avg. latency',Math.round(evaluation.stats.average_latency_ms/100)/10+'s'],['Corrections',evaluation.stats.corrections],['Benchmarks',evaluation.stats.benchmark_matches+'/'+evaluation.stats.benchmark_count]].map(([label,value])=><div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div>
      <div className="research-runs">{evaluation.recent.map(run=><article className="research-turn" key={run.history_id}><strong>{run.question}</strong><p>{run.mode} · {run.status.replaceAll('_',' ')} · {run.retrieved_count} passages · {(run.latency_ms/1000).toFixed(1)}s</p>{run.expected_match !== null && <small>Benchmark: {run.expected_match ? 'matched' : 'not matched'}</small>}</article>)}</div></> : <p className="muted">Evaluation data unavailable.</p>}
    </section>
    <section className="note-banner"><div className="note-icon"><ShieldCheck size={18} /></div><div><strong>Your documents stay local</strong><p>PDF files and Qdrant vectors are stored under this project's data folder. Embeddings are generated on your computer; retrieved excerpts, questions and limited prior verified turns (if using a follow-up) are sent to Groq. OCR, when enabled, runs locally.</p></div></section>
  </div>;
}

export default App;
