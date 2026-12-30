const BASE = '/api/v1';

async function req(path: string, init?: RequestInit) {
  const r = await fetch(`${BASE}${path}`, init);
  if (!r.ok) {
    const text = await r.text();
    throw new Error(`${r.status} ${text.slice(0, 200)}`);
  }
  return r.json();
}

export async function predictSingle(smiles: string, targetName: string) {
  return req('/predict/single', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ smiles, target_name: targetName }),
  });
}

export async function listTargets() {
  return req('/targets');
}

export async function createTarget(name: string, proteinSequence: string) {
  return req('/targets', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, protein_sequence: proteinSequence }),
  });
}

export async function startScreening(
  libraryPath: string,
  mode: string,
  checkpoint?: string,
  targetConfig?: string,
) {
  const body: Record<string, unknown> = {
    model_id: 0,
    library_path: libraryPath,
    mode,
  };
  // Only send optional fields when set so the backend defaults apply.
  if (checkpoint) body.checkpoint = checkpoint;
  if (targetConfig) body.target_config = targetConfig;
  return req('/screen/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export async function screeningStatus(jobId: number) {
  return req(`/screen/${jobId}`);
}

export async function screeningResults(jobId: number, page = 1, perPage = 50) {
  return req(`/screen/${jobId}/results?page=${page}&per_page=${perPage}`);
}
