import React, { useEffect, useRef, useState } from 'react';
import {
  predictSingle, listTargets, createTarget,
  startScreening, screeningStatus, screeningResults,
} from './api/client';

type Tab = 'projects' | 'data' | 'training' | 'screening' | 'results';

const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<Tab>('projects');
  const tabs: { key: Tab; label: string }[] = [
    { key: 'projects', label: 'Project Manager' },
    { key: 'data', label: 'Data Workspace' },
    { key: 'training', label: 'Model Trainer' },
    { key: 'screening', label: 'Virtual Screening' },
    { key: 'results', label: 'Result Explorer' },
  ];
  return (
    <div style={{ display: 'flex', height: '100vh', fontFamily: 'system-ui' }}>
      <nav style={{ width: 220, background: '#1a1a2e', color: '#eee', padding: 20 }}>
        <h2 style={{ margin: '0 0 24px 0', fontSize: 18 }}>ThermoVS</h2>
        {tabs.map(t => (
          <div key={t.key} onClick={() => setActiveTab(t.key)}
            style={{ padding: '10px 8px', cursor: 'pointer', borderRadius: 6,
              marginBottom: 4, fontWeight: activeTab === t.key ? 700 : 400,
              background: activeTab === t.key ? 'rgba(255,255,255,0.15)' : 'transparent' }}>
            {t.label}
          </div>
        ))}
      </nav>
      <main style={{ flex: 1, padding: 32, overflow: 'auto', background: '#f5f5f5' }}>
        {activeTab === 'projects' && <Projects />}
        {activeTab === 'data' && <Predict />}
        {activeTab === 'training' && <Training />}
        {activeTab === 'screening' && <Screening />}
        {activeTab === 'results' && <Results />}
      </main>
    </div>
  );
};

function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    fn().then(
      d => { if (!cancelled) setData(d); },
      e => { if (!cancelled) setError(String(e)); },
    ).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return { data, error, loading };
}

const Section: React.FC<{ title: string; children: React.ReactNode }> = ({ title, children }) => (
  <div><h1 style={{ marginTop: 0 }}>{title}</h1>{children}</div>
);
const Pre: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <pre style={{ background: '#fff', padding: 12, overflow: 'auto' }}>{children}</pre>
);

function Projects() {
  const [name, setName] = useState('');
  const [seq, setSeq] = useState('');
  const [msg, setMsg] = useState('');
  const [tick, setTick] = useState(0);
  const { data, loading, error } = useAsync(listTargets, [tick]);
  const targets = (data as { targets?: { id: number; name: string; status: string }[] } | null)?.targets ?? [];
  return (
    <Section title="Projects">
      <p>Targets registered in the backend database.</p>
      {loading && <p>Loading…</p>}
      {error && <p style={{ color: 'red' }}>{error}</p>}
      <ul>{targets.map(t => <li key={t.id}>#{t.id} {t.name} — {t.status}</li>)}</ul>
      <div style={{ marginTop: 16 }}>
        <input placeholder="Target name" value={name} onChange={e => setName(e.target.value)} style={{ marginRight: 8 }} />
        <input placeholder="Protein sequence (optional)" value={seq} onChange={e => setSeq(e.target.value)} style={{ marginRight: 8, width: 280 }} />
        <button disabled={!name.trim()} onClick={async () => {
          try {
            const r = await createTarget(name, seq);
            setMsg(`Created #${r.id} ${r.name}`);
            setName(''); setSeq('');
            setTick(t => t + 1);
          } catch (e) { setMsg(String(e)); }
        }}>Create target</button>
        {msg && <p>{msg}</p>}
      </div>
    </Section>
  );
}

type Prediction = {
  method: string;
  embedding_norm: number;
  dG_cal: number | null;
  confidence: number;
  note?: string;
};

function Predict() {
  const [smiles, setSmiles] = useState('CCO');
  const [target, setTarget] = useState('default');
  const [out, setOut] = useState<Prediction | null>(null);
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState(false);
  return (
    <Section title="Data Workspace — Single Prediction">
      <p>Score one molecule with the loaded checkpoint (POST /predict/single).</p>
      <input value={smiles} onChange={e => setSmiles(e.target.value)}
        style={{ marginRight: 8, width: 320 }} />
      <input value={target} onChange={e => setTarget(e.target.value)}
        style={{ marginRight: 8 }} />
      <button disabled={busy} onClick={async () => {
        setBusy(true); setErr('');
        try { setOut(await predictSingle(smiles, target) as Prediction); }
        catch (e) { setOut(null); setErr(String(e)); }
        finally { setBusy(false); }
      }}>{busy ? 'Predicting…' : 'Predict'}</button>
      {err && <p style={{ color: 'red' }}>{err}</p>}
      {out && (
        <table style={{ marginTop: 16, borderCollapse: 'collapse' }}>
          <tbody>
            <tr><td style={{ padding: 4 }}>ΔG (kcal/mol)</td>
              <td style={{ padding: 4 }}>
                {out.dG_cal == null ? 'not available' : out.dG_cal}
              </td></tr>
            <tr><td style={{ padding: 4 }}>Confidence</td>
              <td style={{ padding: 4 }}>{out.confidence}</td></tr>
            <tr><td style={{ padding: 4 }}>Method</td>
              <td style={{ padding: 4 }}>{out.method}</td></tr>
            <tr><td style={{ padding: 4 }}>Embedding ‖h‖</td>
              <td style={{ padding: 4 }}>{out.embedding_norm}</td></tr>
          </tbody>
        </table>
      )}
      {out?.note && <p style={{ color: '#555', maxWidth: 640 }}>{out.note}</p>}
    </Section>
  );
}

function Training() {
  return (
    <Section title="Model Trainer">
      <p>Training runs on a GPU-enabled machine; see README for setup, data preparation, and training commands.</p>
      <p>Checkpoints produced there can be served here via <code>--checkpoint</code>.</p>
    </Section>
  );
}

type JobStatus = { job_id: number; progress: number; status: string; mode: string };

function Screening() {
  const [lib, setLib] = useState('');
  const [mode, setMode] = useState('fast');
  const [checkpoint, setCheckpoint] = useState('');
  const [targetConfig, setTargetConfig] = useState('');
  const [msg, setMsg] = useState('');
  const [err, setErr] = useState('');
  const [jobId, setJobId] = useState<number | null>(null);
  const [status, setStatus] = useState<JobStatus | null>(null);
  const timer = useRef<number | null>(null);

  const stopPolling = () => {
    if (timer.current !== null) window.clearInterval(timer.current);
    timer.current = null;
  };

  useEffect(() => {
    stopPolling();
    if (jobId == null) { setStatus(null); return; }
    let alive = true;
    const poll = () => {
      screeningStatus(jobId)
        .then(s => { if (alive) setStatus(s as JobStatus); })
        .catch(e => { if (alive) { setErr(String(e)); stopPolling(); } });
    };
    poll();
    timer.current = window.setInterval(poll, 1500);
    return () => { alive = false; stopPolling(); };
  }, [jobId]);

  const done = status != null && (status.status === 'completed' || status.status === 'failed');
  useEffect(() => {
    if (done) stopPolling();
  }, [done]);

  const pct = Math.min(100, Math.max(0, (status?.progress ?? 0) * 100));

  return (
    <Section title="Virtual Screening">
      <p>Submit a library (server-side path) and poll job status.</p>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxWidth: 520 }}>
        <input placeholder="/path/to/library.smi (on server)" value={lib}
          onChange={e => setLib(e.target.value)} style={{ width: 360 }} />
        <input placeholder="checkpoint (blank = server default)" value={checkpoint}
          onChange={e => setCheckpoint(e.target.value)} style={{ width: 360 }} />
        <input placeholder="target config yaml (blank = template)" value={targetConfig}
          onChange={e => setTargetConfig(e.target.value)} style={{ width: 360 }} />
        <select value={mode} onChange={e => setMode(e.target.value)}>
          <option value="fast">fast</option>
          <option value="accurate">accurate</option>
          <option value="ensemble">ensemble</option>
        </select>
      </div>
      <button style={{ marginTop: 12 }} disabled={!lib.trim()} onClick={async () => {
        setMsg(''); setErr(''); setStatus(null); setJobId(null);
        try {
          const r = await startScreening(
            lib.trim(), mode, checkpoint.trim() || undefined,
            targetConfig.trim() || undefined,
          ) as { job_id: number; status: string; note?: string };
          setJobId(r.job_id);
          setStatus({ job_id: r.job_id, progress: 0, status: r.status, mode });
          if (r.note) setMsg(r.note);
        } catch (e) { setErr(String(e)); }
      }}>Start screening</button>
      {msg && <p style={{ color: '#8a6d3b' }}>{msg}</p>}
      {err && <p style={{ color: 'red' }}>{err}</p>}
      {status && (
        <div style={{ marginTop: 16 }}>
          <div>Job #{status.job_id} — {status.status} ({Math.round(pct)}%)</div>
          <div style={{ background: '#ddd', height: 8, borderRadius: 4, marginTop: 6, width: 320 }}>
            <div style={{ background: '#4a7', height: 8, borderRadius: 4, width: `${pct}%` }} />
          </div>
        </div>
      )}
    </Section>
  );
}

type Hit = Record<string, string | number>;

type ResultsResp = {
  status: string;
  hits: Hit[];
  total: number;
  page?: number;
  per_page?: number;
  error?: string;
};

const PER_PAGE = 50;

function Results() {
  const [jobId, setJobId] = useState('');
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [meta, setMeta] = useState('');
  const [jobError, setJobError] = useState('');
  const [err, setErr] = useState('');
  const [page, setPage] = useState(1);
  const [total, setTotal] = useState(0);
  const columns = hits && hits.length > 0 ? Object.keys(hits[0]) : [];
  const lastPage = Math.max(1, Math.ceil(total / PER_PAGE));

  const load = async (id: number, p: number) => {
    setErr('');
    try {
      const r = await screeningResults(id, p, PER_PAGE) as ResultsResp;
      setHits(r.hits);
      setTotal(r.total);
      setPage(p);
      setJobError(r.error ?? '');
      setMeta(`${r.total} hit(s), job status: ${r.status}`);
    } catch (e) {
      setHits(null); setJobError(''); setErr(String(e));
    }
  };

  return (
    <Section title="Result Explorer">
      <p>Fetch ranked hits for a completed job (GET /screen/{'{job_id}'}/results).</p>
      <input placeholder="job id" value={jobId} onChange={e => setJobId(e.target.value)}
        style={{ marginRight: 8 }} />
      <button disabled={!jobId.trim()} onClick={() => load(Number(jobId), 1)}>
        Load results
      </button>
      {err && <p style={{ color: 'red' }}>{err}</p>}
      {jobError && (
        <p style={{ color: 'red', maxWidth: 720 }}>Job failed: {jobError}</p>
      )}
      {meta && <p>{meta}</p>}
      {hits && hits.length > 0 && (
        <table style={{ background: '#fff', borderCollapse: 'collapse', fontSize: 13 }}>
          <thead>
            <tr>{columns.map(c => (
              <th key={c} style={{ textAlign: 'left', padding: 6, borderBottom: '1px solid #ccc' }}>{c}</th>
            ))}</tr>
          </thead>
          <tbody>
            {hits.map((row, i) => (
              <tr key={i}>{columns.map(c => (
                <td key={c} style={{ padding: 6, borderBottom: '1px solid #eee' }}>{String(row[c])}</td>
              ))}</tr>
            ))}
          </tbody>
        </table>
      )}
      {hits && hits.length === 0 && !jobError && <p>No hits yet.</p>}
      {hits && hits.length > 0 && (
        <div style={{ marginTop: 12 }}>
          <button disabled={page <= 1} onClick={() => load(Number(jobId), page - 1)}
            style={{ marginRight: 8 }}>Prev</button>
          <span>Page {page} / {lastPage}</span>
          <button disabled={page >= lastPage} onClick={() => load(Number(jobId), page + 1)}
            style={{ marginLeft: 8 }}>Next</button>
        </div>
      )}
    </Section>
  );
}

export default App;
