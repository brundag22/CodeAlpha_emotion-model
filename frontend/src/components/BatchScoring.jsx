import { useRef, useState } from 'react'
import { predictFiles } from '../api.js'
import { emotionColor } from './LiveStudio.jsx'

function SummaryCard({ label, value, hint, tone = 'text-white' }) {
  return (
    <div className="panel p-4">
      <div className="card-title">{label}</div>
      <div className={`mt-1 text-2xl font-semibold ${tone}`}>{value}</div>
      {hint && <div className="text-xs text-slate-500 mt-0.5">{hint}</div>}
    </div>
  )
}

export default function BatchScoring() {
  const [files, setFiles] = useState([])
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef(null)

  function addFiles(list) {
    const wavs = Array.from(list).filter((f) =>
      f.name.toLowerCase().endsWith('.wav'),
    )
    const rejected = list.length - wavs.length
    setFiles((prev) => {
      const seen = new Set(prev.map((f) => `${f.name}:${f.size}`))
      const merged = [...prev]
      for (const f of wavs) {
        const key = `${f.name}:${f.size}`
        if (!seen.has(key)) {
          merged.push(f)
          seen.add(key)
        }
      }
      return merged
    })
    setError(
      rejected > 0
        ? `${rejected} file(s) skipped - only .wav audio is accepted.`
        : null,
    )
    setResult(null)
  }

  async function score() {
    if (!files.length) return
    setBusy(true)
    setError(null)
    try {
      setResult(await predictFiles(files))
    } catch (err) {
      setResult(null)
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const summary = result?.summary

  return (
    <div className="space-y-6">
      {/* ------------------------------------------------------ file picker */}
      <div
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragOver(false)
          addFiles(e.dataTransfer.files)
        }}
        className={`panel p-6 text-center cursor-pointer transition-colors ${
          dragOver ? 'border-accent shadow-glow' : 'hover:border-accent/60'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".wav,audio/wav"
          multiple
          className="hidden"
          onChange={(e) => {
            addFiles(e.target.files)
            e.target.value = ''
          }}
        />
        <p className="text-sm text-slate-300">
          Drop multiple <span className="text-accent">.wav</span> clips here, or
          click to browse
        </p>
        <p className="text-xs text-slate-500 mt-1">
          Each file is scored independently; failures never abort the batch
        </p>
      </div>

      {/* ------------------------------------------------------- file list */}
      {files.length > 0 && (
        <div className="panel p-4">
          <div className="flex items-center justify-between mb-3">
            <div className="card-title">
              Queued clips ({files.length})
            </div>
            <div className="flex gap-2">
              <button
                className="btn-ghost !py-1"
                onClick={() => {
                  setFiles([])
                  setResult(null)
                  setError(null)
                }}
              >
                Clear
              </button>
              <button className="btn-primary !py-1" disabled={busy} onClick={score}>
                {busy
                  ? 'Scoring...'
                  : `Score ${files.length} clip${files.length > 1 ? 's' : ''}`}
              </button>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5 max-h-28 overflow-y-auto">
            {files.map((f) => (
              <span key={`${f.name}:${f.size}`} className="chip bg-raised text-slate-300">
                {f.name}
              </span>
            ))}
          </div>
        </div>
      )}

      {busy && (
        <div className="panel p-6 text-center text-sm text-accent animate-pulse">
          Scoring batch...
        </div>
      )}
      {error && (
        <div className="panel border-bad/50 p-4 text-sm text-bad">{error}</div>
      )}

      {/* --------------------------------------------------------- summary */}
      {summary && (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <SummaryCard
              label="Clips processed"
              value={summary.total_clips}
              hint={`${summary.successful} ok · ${summary.failed} failed`}
              tone={summary.failed ? 'text-warn' : 'text-good'}
            />
            <SummaryCard
              label="Dominant emotion"
              value={
                summary.dominant_emotion ? (
                  <span
                    className="capitalize"
                    style={{ color: emotionColor(summary.dominant_emotion) }}
                  >
                    {summary.dominant_emotion}
                  </span>
                ) : (
                  '—'
                )
              }
              hint={
                summary.dominant_emotion
                  ? `${summary.emotion_counts[summary.dominant_emotion]} of ${summary.successful} clips`
                  : 'no successful clips'
                }
            />
            <SummaryCard
              label="Avg confidence"
              value={
                summary.avg_confidence != null
                  ? `${summary.avg_confidence}%`
                  : '—'
              }
              hint="mean over successful clips"
            />
            <SummaryCard
              label="Emotions found"
              value={Object.keys(summary.emotion_counts).length}
              hint={`of ${Object.keys(summary.emotion_counts).length} present`}
            />
            <SummaryCard
              label="Failed"
              value={summary.failed}
              hint={summary.failed ? 'see row errors' : 'all clips scored'}
              tone={summary.failed ? 'text-bad' : 'text-good'}
            />
          </div>

          {/* emotion distribution chips */}
          <div className="flex flex-wrap gap-2 items-center">
            <span className="text-xs uppercase tracking-widest text-slate-400">
              Distribution:
            </span>
            {Object.entries(summary.emotion_counts).map(([name, count]) => (
              <span
                key={name}
                className="chip capitalize"
                style={{
                  backgroundColor: `${emotionColor(name)}22`,
                  color: emotionColor(name),
                }}
              >
                {name}: {count}
              </span>
            ))}
          </div>

          {/* ------------------------------------------------- results table */}
          <div className="panel overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-xs uppercase tracking-wider text-slate-500 border-b border-line">
                  <th className="p-3">#</th>
                  <th className="p-3">File</th>
                  <th className="p-3">Emotion</th>
                  <th className="p-3 text-right">Confidence</th>
                  <th className="p-3 text-right">Duration</th>
                  <th className="p-3 text-right">Energy (RMS)</th>
                </tr>
              </thead>
              <tbody>
                {result.results.map((row, i) => (
                  <tr
                    key={`${row.filename}-${i}`}
                    className="border-b border-line/60"
                  >
                    <td className="p-3 text-slate-500 font-mono text-xs">
                      {i + 1}
                    </td>
                    <td className="p-3 text-slate-200">
                      {row.filename}
                      {!row.ok && (
                        <span className="block text-xs text-bad mt-0.5">
                          {row.error}
                        </span>
                      )}
                    </td>
                    <td className="p-3">
                      {row.ok ? (
                        <span
                          className="chip capitalize"
                          style={{
                            backgroundColor: `${emotionColor(row.predicted_emotion)}22`,
                            color: emotionColor(row.predicted_emotion),
                          }}
                        >
                          {row.predicted_emotion}
                        </span>
                      ) : (
                        <span className="chip bg-bad/15 text-bad">failed</span>
                      )}
                    </td>
                    <td className="p-3 text-right font-mono">
                      {row.confidence != null ? `${row.confidence}%` : '—'}
                    </td>
                    <td className="p-3 text-right font-mono text-slate-400">
                      {row.duration_sec != null
                        ? `${row.duration_sec.toFixed(2)}s`
                        : '—'}
                    </td>
                    <td className="p-3 text-right font-mono text-slate-400">
                      {row.energy_rms != null ? row.energy_rms.toFixed(4) : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
