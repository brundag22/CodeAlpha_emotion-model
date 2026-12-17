// Thin fetch wrappers for the VoiceSense AI API (proxied by Vite in dev).

async function readDetail(res, fallback) {
  try {
    const body = await res.json()
    if (typeof body.detail === 'string') return body.detail
    if (Array.isArray(body.detail)) {
      return body.detail.map((e) => e.msg || JSON.stringify(e)).join('; ')
    }
  } catch {
    /* non-JSON error body */
  }
  return fallback
}

async function getJSON(path) {
  const res = await fetch(path)
  if (!res.ok) throw new Error(await readDetail(res, `${res.status} ${res.statusText}`))
  return res.json()
}

async function postForm(path, formData) {
  const res = await fetch(path, { method: 'POST', body: formData })
  if (!res.ok) throw new Error(await readDetail(res, `${res.status} ${res.statusText}`))
  return res.json()
}

export function fetchHealth() {
  return getJSON('/api/health')
}

export function fetchMetrics() {
  return getJSON('/api/metrics')
}

export function fetchSamples() {
  return getJSON('/api/samples')
}

export function predictFile(file) {
  const fd = new FormData()
  fd.append('file', file, file.name || 'audio.wav')
  return postForm('/api/predict', fd)
}

export function predictFiles(files) {
  const fd = new FormData()
  for (const file of files) fd.append('files', file, file.name)
  return postForm('/api/batch-predict', fd)
}

// Download a bundled demo clip and score it like any other upload.
export async function predictSampleUrl(url) {
  const res = await fetch(url)
  if (!res.ok) throw new Error(await readDetail(res, 'Sample download failed'))
  const blob = await res.blob()
  const name = url.split('/').pop() || 'sample.wav'
  return predictFile(new File([blob], name, { type: 'audio/wav' }))
}
