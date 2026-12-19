import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
// React Bits components (downloaded registry, copied in — see ATTRIBUTION.md)
import Aurora from './components/reactbits/Aurora.jsx';
import SpotlightCard from './components/reactbits/SpotlightCard.jsx';
import AnimatedList from './components/reactbits/AnimatedList.jsx';
import ShinyText from './components/reactbits/ShinyText.jsx';
import ClickSpark from './components/reactbits/ClickSpark.jsx';

const AGENTS = [
  { name: 'supervisor', role: 'plan · delegate · budget · gate' },
  { name: 'researcher', role: 'kb_search · web stub' },
  { name: 'analyst', role: 'Analyst/Coder · calculator' },
  { name: 'writer', role: 'drafts report · notes' },
  { name: 'reviewer', role: 'groundedness check' }
];
const wait = ms => new Promise(r => setTimeout(r, ms));

export default function App() {
  const [api, setApi] = useState(false);
  const [mode, setMode] = useState('detecting backend…');
  const [goal, setGoal] = useState('Research RAG hybrid search, calculate 15% of 2400, and write a report');
  const [requireApproval, setRequireApproval] = useState(false);
  const [status, setStatus] = useState('ready');
  const [trace, setTrace] = useState([
    { agent: 'supervisor', type: 'ready', message: 'Launch a run — delegation, tool calls and the HITL gate appear in this timeline.' }
  ]);
  const [active, setActive] = useState(null);
  const [done, setDone] = useState([]);
  const [budget, setBudget] = useState({ used: 0, max: 4000, cost: 0 });
  const [gate, setGate] = useState(null); // {reason}
  const [result, setResult] = useState('');
  const [memory, setMemory] = useState([]);
  const [memoryStats, setMemoryStats] = useState('');
  const [memQuery, setMemQuery] = useState('');
  const runRef = useRef(null);
  const simGateRef = useRef(null);

  const loadMemory = useCallback(async (q = '') => {
    try {
      const res = await fetch('/memory' + (q ? `?q=${encodeURIComponent(q)}` : ''));
      if (!res.ok) return;
      const m = await res.json();
      const items = q && m.recall?.length ? m.recall : m.semantic.slice(0, 6);
      setMemory(items.map(s => ({ content: String(s.content ?? '').slice(0, 180), source: s.source || 'semantic' })));
      setMemoryStats(`${m.stats.episodic_count} episodic events · ${m.stats.semantic_count} semantic memories · ${m.stats.backend}`);
    } catch { /* standalone simulation */ }
  }, []);

  useEffect(() => {
    fetch('/health')
      .then(r => (r.ok ? r.json() : Promise.reject(new Error('no api'))))
      .then(h => {
        setApi(true);
        setMode(`live API · LLM: ${h.llm} · auth: ${h.auth_mode}`);
        loadMemory();
      })
      .catch(() => setMode('standalone simulation (no backend)'));
  }, [loadMemory]);

  const pushEvent = useCallback((agent, type, message) => {
    setTrace(prev => [{ agent, type, message }, ...prev].slice(0, 80));
  }, []);

  const renderRun = useCallback(run => {
    runRef.current = run;
    setStatus(`run ${run.id} · ${run.status}`);
    setBudget({ used: run.tokens_used, max: run.max_tokens, cost: run.cost_usd });
    setTrace([...run.trace].reverse().map(t => ({ agent: t.agent, type: t.type, message: t.message })));
    const finished = [...new Set(run.trace.filter(t => t.type === 'agent_done').map(t => t.agent))];
    setDone(finished);
    if (run.status === 'completed') {
      setActive('reviewer');
      setResult(run.result || '');
      setGate(null);
      loadMemory();
    } else if (run.status === 'awaiting_approval') {
      setActive('writer');
      setGate({ reason: `${run.pending_action?.reason || 'approval required'} — approve, edit, or reject before the writer commits.` });
    } else {
      setGate(null);
      setActive(run.plan?.[run.step_index] || null);
      if (run.result) setResult(run.result);
    }
  }, [loadMemory]);

  async function simulate(goalText) {
    setTrace([]);
    setDone([]);
    let tokens = 0;
    const risky = /delete|deploy|publish|payment|production/i.test(goalText);
    const step = async (agent, message) => {
      setActive(agent === 'supervisor' ? null : agent);
      pushEvent(agent, 'step', message);
      tokens += 420;
      setBudget({ used: tokens, max: 4000, cost: tokens * 0.000002 });
      await wait(700);
      if (agent !== 'supervisor') setDone(prev => [...new Set([...prev, agent])]);
    };
    await step('supervisor', 'Plan created: researcher → analyst → writer → reviewer');
    await step('researcher', 'kb_search over seeded docs — evidence retrieved, confidence 0.85');
    await step('analyst', 'calculator tool used where numbers appear; analysis drafted');
    if (risky || requireApproval) {
      pushEvent('supervisor', 'hitl_gate', risky ? 'HITL gate: risky action keyword detected' : 'HITL gate: approval required');
      setGate({ reason: 'Simulation gate — approve to let the writer commit, or reject to stop the run.' });
      setActive('writer');
      const decision = await new Promise(res => { simGateRef.current = res; });
      setGate(null);
      if (decision === 'reject') {
        pushEvent('human', 'hitl_reject', 'Rejected at gate — run stopped safely.');
        setStatus('rejected (simulation)');
        setActive(null);
        return;
      }
      pushEvent('human', 'hitl_approve', `Approved${decision === 'edit' ? ' with edited instruction' : ''} — resuming.`);
    }
    await step('writer', 'Report drafted from evidence; note saved to semantic memory');
    await step('reviewer', 'Draft checked against evidence — grounded, no unsupported claims');
    await step('supervisor', 'Run completed. Semantic memory written for future recall.');
    setActive('reviewer');
    setResult(`Report: ${goalText}\n\n(Simulation output — start the FastAPI backend for real tool results, traces and memory.)`);
    setMemory([{ content: 'Outcome stored for TF-IDF recall.', source: 'semantic' }]);
    setStatus('completed (simulation)');
  }

  async function launch(goalOverride) {
    const goalText = (goalOverride ?? goal).trim();
    if (goalText.length < 3) { setStatus('goal too short'); return; }
    setResult('');
    setGate(null);
    setDone([]);
    if (!api) { setStatus('running (simulation)…'); simulate(goalText); return; }
    setStatus('running…');
    try {
      const r = await fetch('/runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: goalText, require_approval: requireApproval })
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) { setStatus(`error: ${typeof data.detail === 'string' ? data.detail : r.status}`); return; }
      renderRun(data);
    } catch { setStatus('error: backend unreachable'); }
  }

  async function gateAction(kind) {
    if (!api) { simGateRef.current?.(kind); return; }
    const run = runRef.current;
    if (!run) return;
    let body = {};
    if (kind === 'edit') body = { edited_instruction: window.prompt('Add an instruction for the writer:', 'keep it concise') || '' };
    if (kind === 'reject') body = { reason: 'rejected from UI' };
    const path = kind === 'reject' ? 'reject' : 'approve';
    const send = tok => fetch(`/runs/${encodeURIComponent(run.id)}/${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Admin-Token': tok || '' },
      body: JSON.stringify(body)
    });
    try {
      let r = await send(sessionStorage.getItem('adminToken'));
      if (r.status === 401) {
        const tok = window.prompt('Admin token required (ADMIN_TOKEN):');
        if (tok) { sessionStorage.setItem('adminToken', tok); r = await send(tok); }
      }
      const data = await r.json().catch(() => ({}));
      if (!r.ok) { setStatus(`error: ${typeof data.detail === 'string' ? data.detail : r.status}`); return; }
      renderRun(data);
    } catch { setStatus('error: backend unreachable'); }
  }

  const traceItems = useMemo(
    () => trace.map((t, i) => ({
      id: `${trace.length - i}-${t.agent}-${t.type}`,
      title: `${t.agent} · ${t.type}`,
      description: t.message,
      meta: t.type.startsWith('hitl') ? 'HITL' : ''
    })),
    [trace]
  );
  const pct = Math.min(100, budget.max ? (budget.used / budget.max) * 100 : 0);

  return (
    <ClickSpark sparkColor="#ffb02e" sparkCount={10} sparkRadius={26}>
      <div className="shell">
        <header className="topbar">
          <div>
            <h1>
              Agent <ShinyText text="Orchestration" color="#ffb02e" shineColor="#fff3d6" speed={3} /> System
            </h1>
            <p className="sub">
              Ops console for a supervisor-led multi-agent system: delegation, tool use,
              persistent memory and a human-in-the-loop gate.
            </p>
          </div>
          <div className="mode-pill" role="status">● {mode}</div>
        </header>

        <section className="aurora-band" aria-label="Agent status">
          <div className="aurora-bg" aria-hidden="true">
            <Aurora colorStops={['#ff6b4a', '#ffb02e', '#7b2d8b']} amplitude={0.9} blend={0.55} speed={0.7} />
          </div>
          <div className="agent-row">
            {AGENTS.map(a => (
              <SpotlightCard
                key={a.name}
                className={`agent-node${active === a.name ? ' is-active' : ''}${done.includes(a.name) ? ' is-done' : ''}`}
                spotlightColor="rgba(255, 176, 46, 0.35)"
              >
                <span className="agent-dot" aria-hidden="true" />
                <strong>{a.name}</strong>
                <span>{a.role}</span>
                <em>{active === a.name ? 'active' : done.includes(a.name) ? 'done' : 'idle'}</em>
              </SpotlightCard>
            ))}
          </div>
        </section>

        <main className="console-grid">
          <div className="col">
            <SpotlightCard className="panel" spotlightColor="rgba(255, 107, 74, 0.28)">
              <h2>Launch a run</h2>
              <label className="field-label" htmlFor="goal">Goal</label>
              <textarea
                id="goal"
                value={goal}
                maxLength={2000}
                rows={3}
                onChange={e => setGoal(e.target.value)}
              />
              <div className="row">
                <button type="button" className="btn-primary" onClick={() => launch()}>▶ Launch run</button>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    const risky = 'Research agent memory and publish the report to production';
                    setGoal(risky);
                    launch(risky);
                  }}
                >
                  Try risky goal (HITL)
                </button>
                <label className="check">
                  <input type="checkbox" checked={requireApproval} onChange={e => setRequireApproval(e.target.checked)} />
                  Require approval
                </label>
              </div>
              <p className="status" role="status">{status}</p>
              <div className="budget">
                <span>Budget: {budget.used} / {budget.max} tokens · ${Number(budget.cost).toFixed(6)} estimated (mock pricing)</span>
                <div className="meter" aria-hidden="true"><i style={{ width: `${pct}%` }} /></div>
              </div>
              {gate && (
                <div className="gate" role="alert">
                  <strong>⏸ Human-in-the-loop gate</strong>
                  <p>{gate.reason}</p>
                  <div className="row">
                    <button type="button" className="btn-primary" onClick={() => gateAction('approve')}>Approve &amp; resume</button>
                    <button type="button" className="btn-ghost" onClick={() => gateAction('edit')}>Edit instruction + approve</button>
                    <button type="button" className="btn-ghost" onClick={() => gateAction('reject')}>Reject</button>
                  </div>
                </div>
              )}
              {result && <pre className="result">{result}</pre>}
            </SpotlightCard>

            <SpotlightCard className="panel" spotlightColor="rgba(123, 45, 139, 0.4)">
              <h2>Persistent memory</h2>
              <p className="muted">
                Episodic log (what happened) + semantic TF-IDF recall (what was learned),
                stored in SQLite. Completed runs write a semantic memory later runs recall.
              </p>
              <div className="row">
                <input
                  className="search"
                  value={memQuery}
                  maxLength={500}
                  placeholder="Search memory…"
                  aria-label="Search memory"
                  onChange={e => setMemQuery(e.target.value)}
                  onKeyDown={e => { if (e.key === 'Enter') loadMemory(memQuery.trim()); }}
                />
                <button type="button" className="btn-ghost" onClick={() => loadMemory(memQuery.trim())}>Search</button>
                <button type="button" className="btn-ghost" onClick={() => { setMemQuery(''); loadMemory(); }}>Refresh</button>
              </div>
              <ul className="memory-list">
                {memory.length === 0 && <li>No memories loaded yet — complete a run or connect the backend.</li>}
                {memory.map((m, i) => (
                  <li key={i}><b>{m.source}</b> {m.content}</li>
                ))}
              </ul>
              {memoryStats && <p className="muted small">{memoryStats}</p>}
            </SpotlightCard>
          </div>

          <section className="panel trace-panel" aria-label="Live run timeline">
            <h2>Live run timeline</h2>
            <p className="muted">Every delegation, tool call, state transition and human decision, newest first.</p>
            <AnimatedList
              items={traceItems}
              width="100%"
              maxHeight={620}
              accentColor="#ffb02e"
              showGradients={false}
              selectOnHover={false}
              renderItem={item => (
                <span className="trace-item">
                  <span className="trace-title">{item.title}{item.meta ? <em> {item.meta}</em> : null}</span>
                  <span className="trace-desc">{item.description}</span>
                </span>
              )}
            />
          </section>
        </main>

        <footer className="footer">
          Frontend built with React Bits components (Aurora, SpotlightCard, AnimatedList,
          ShinyText, ClickSpark) — see frontend/ATTRIBUTION.md. LLM: Gemini
          primary, Groq fallback via env keys; deterministic mock if none set.
        </footer>
      </div>
    </ClickSpark>
  );
}
