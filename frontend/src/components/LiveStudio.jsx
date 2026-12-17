import { useEffect, useRef, useState } from 'react'
import { fetchSamples, predictFile, predictSampleUrl } from '../api.js'

const EMOTION_COLORS = {
  angry: '#F87171',
  fearful: '#A78BFA',
  happy: '#FBBF24',
  neutral: '#94A3B8',
  sad: '#38BDF8',
  surprised: '#34D399',
}

const METRIC_LABELS = {
  energy_rms: 'Energy (RMS)',
  pitch_brightness_hz: 'Spectral centroid',
  speaking_activity_zcr: 'Zero-crossing rate',
  spectral_flatness: 'Spectral flatness',
  spectral_bandwidth_hz: 'Spectral bandwidth',
}

const METRIC_FORMAT = {
  energy_rms: (v) => v.toFixed(4),
  pitch_brightness_hz: (v) => `${v.toFixed(0)} Hz`,
  speaking_activity_zcr: (v) => v.toFixed(4),
  spectral_flatness: (v) => v.toFixed(4),
  spectral_bandwidth_hz: (v) => `${v.toFixed(0)} Hz`,
}

export function emotionColor(name) {
  return EMOTION_COLORS[name] || '#38BDF8'
}

function Waveform({ points }) {
  const width = 640
  const height = 140
  const bucket = width / points.length
  const mid = height / 2
  const scale = height / 2 - 6
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-auto"
      role="img"
      aria-label="Waveform min-max envelope"
    >
      <rect x="0" y="0" width={width} height={height} fill="#0B1120" rx="6" />
      <line x1="0" y1={mid} x2={width} y2={mid} stroke="#243044" />
      {points.map(([mn, mx], i) => (
        <rect
          key={i}
          x={i * bucket + 0.4}
          y={mid - mx * scale}
          width={Math.max(bucket - 0.8, 1)}
          height={Math.max((mx - mn) * scale, 1.2)}
          fill="#38BDF8"
          opacity="0.85"
        />
      ))}
    </svg>
  )
}

function Spectrogram({ frames }) {
  // frames: 32 time steps x 40 mel bands (API payload), rendered with
  // time on the x axis and mel bands (low at the bottom) on the y axis.
  const cols = frames.length
  const rows = frames[0]?.length || 0
  const width = 640
  const height = 176
  const cellW = width / cols
  const cellH = height / rows
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-auto"
      role="img"
      aria-label="Mel spectrogram"
    >
      <rect x="0" y="0" width={width} height={height} fill="#0B1120" rx="6" />
      {frames.map((frame, t) =>
        frame.map((value, m) => (
          <rect
            key={`${t}-${m}`}
            x={t * cellW}
            y={(rows - 1 - m) * cellH}
            width={cellW + 0.5}
            height={cellH + 0.5}
            fill={`hsl(${(220 - 200 * value).toFixed(0)} 85% ${(
              18 +
              52 * value
            ).toFixed(0)}%)`}
          />
        )),
      )}
    </svg>
  )
}

function ProbabilityBars({ probabilities, predicted }) {
  const entries = Object.entries(probabilities).sort((a, b) => b[1] - a[1])
  return (
    <div className="space-y-2">
      {entries.map(([name, value]) => (
        <div key={name} className="flex items-center gap-3 text-sm">
          <span
            className={`w-20 shrink-0 text-right ${
              name === predicted ? 'text-white font-medium' : 'text-slate-400'
            }`}
          >
            {name}
          </span>
          <div className="flex-1 h-4 bg-raised rounded overflow-hidden">
            <div
              className="h-full rounded transition-all duration-500"
              style={{
                width: `${(value * 100).toFixed(1)}%`,
                backgroundColor: emotionColor(name),
                opacity: name === predicted ? 1 : 0.55,
              }}
            />
          </div>
          <span className="w-12 text-right font-mono text-xs text-slate-300">
            {(value * 100).toFixed(1)}%
          </span>
        </div>
      ))}
    </div>
  )
}

export default function LiveStudio() {
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [samples, setSamples] = useState([])
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef(null)

  useEffect(() => {
    fetchSamples()
      .then((payload) => setSamples(payload.samples))
      .catch(() => setSamples([]))
  }, [])

  async function runPrediction(request) {
    setBusy(true)
    setError(null)
    try {
      setResult(await request)
    } catch (err) {
      setResult(null)
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  function handleFiles(files) {
    const file = files && files[0]
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.wav')) {
      setResult(null)
      setError(`'${file.name}' is not a .wav file - VoiceSense accepts WAV audio only.`)
      return
    }
    runPrediction(predictFile(file))
  }

  return (
    <div className="space-y-6">
      {/* ---------------------------------------------------- upload zone */}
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
          handleFiles(e.dataTransfer.files)
        }}
        className={`panel p-8 text-center cursor-pointer transition-colors ${
          dragOver ? 'border-accent shadow-glow' : 'hover:border-accent/60'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".wav,audio/wav"
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files)
            e.target.value = ''
          }}
        />
        <div className="text-3xl mb-2" aria-hidden>
          🎙️
        </div>
        <p className="text-sm text-slate-300">
          Drop a <span className="text-accent">.wav</span> file here, or click to
          browse
        </p>
        <p className="text-xs text-slate-500 mt-1">
          Decoded, resampled to 16 kHz and scored locally - nothing is uploaded
        </p>
      </div>

      {/* ---------------------------------------------------- demo samples */}
      {samples.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs uppercase tracking-widest text-slate-400 mr-1">
            Try a sample:
          </span>
          {samples.map((sample) => (
            <button
              key={sample.filename}
              disabled={busy}
              onClick={() => runPrediction(predictSampleUrl(sample.url))}
              className="btn-ghost !py-1 !px-3"
              style={{ borderColor: emotionColor(sample.emotion) }}
            >
              <span
                className="w-2 h-2 rounded-full"
                style={{ backgroundColor: emotionColor(sample.emotion) }}
              />
              {sample.emotion}
            </button>
          ))}
        </div>
      )}

      {/* ------------------------------------------------------- feedback */}
      {busy && (
        <div className="panel p-6 text-center text-sm text-accent animate-pulse">
          Analyzing waveform - extracting 198 acoustic features...
        </div>
      )}
      {error && (
        <div className="panel border-bad/50 p-4 text-sm text-bad">{error}</div>
      )}

      {/* ------------------------------------------------------- results */}
      {result && !busy && (
        <div className="space-y-6">
          {/* hero: prediction + probabilities */}
          <div className="panel p-6 grid gap-6 md:grid-cols-[280px_1fr]">
            <div className="flex flex-col items-center justify-center text-center">
              <div className="text-xs uppercase tracking-widest text-slate-400">
                Predicted emotion
              </div>
              <div
                className="text-4xl font-semibold mt-2 capitalize"
                style={{ color: emotionColor(result.predicted_emotion) }}
              >
                {result.predicted_emotion}
              </div>
              <div className="mt-3 text-5xl font-bold text-white">
                {result.confidence.toFixed(1)}
                <span className="text-2xl text-slate-400">%</span>
              </div>
              <div className="text-xs text-slate-500 mt-1">confidence</div>
              <div className="text-xs text-slate-500 mt-3 font-mono">
                {result.filename} · {result.duration_sec.toFixed(2)}s
              </div>
            </div>
            <div>
              <div className="card-title mb-3">Class probabilities</div>
              <ProbabilityBars
                probabilities={result.probabilities}
                predicted={result.predicted_emotion}
              />
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-[1.6fr_1fr]">
            {/* visuals */}
            <div className="space-y-6">
              <div className="panel p-4">
                <div className="card-title mb-2">Waveform envelope</div>
                <Waveform points={result.waveform} />
              </div>
              <div className="panel p-4">
                <div className="card-title mb-2">Mel spectrogram (32 x 40)</div>
                <Spectrogram frames={result.spectrogram} />
                <div className="flex items-center gap-2 mt-2 text-[10px] text-slate-500">
                  <span>quiet</span>
                  <div
                    className="h-2 flex-1 rounded"
                    style={{
                      background:
                        'linear-gradient(90deg, hsl(220 85% 18%), hsl(140 85% 44%), hsl(20 85% 70%))',
                    }}
                  />
                  <span>loud</span>
                </div>
              </div>
            </div>

            {/* profile + explanations */}
            <div className="space-y-6">
              <div className="panel p-4">
                <div className="card-title mb-3">Acoustic profile</div>
                <dl className="space-y-2 text-sm">
                  {Object.entries(result.acoustic_profile).map(([key, value]) => (
                    <div
                      key={key}
                      className="flex items-center justify-between gap-2 border-b border-line/60 pb-2 last:border-0"
                    >
                      <dt className="text-slate-400">
                        {METRIC_LABELS[key] || key}
                      </dt>
                      <dd className="font-mono text-slate-100">
                        {METRIC_FORMAT[key]
                          ? METRIC_FORMAT[key](value)
                          : String(value)}
                      </dd>
                    </div>
                  ))}
                </dl>
              </div>

              <div className="panel p-4">
                <div className="card-title mb-3">Why this prediction?</div>
                <ul className="space-y-3 text-sm">
                  {result.explanation.map((item) => (
                    <li key={item.metric} className="flex gap-2">
                      <span
                        className={`chip shrink-0 ${
                          item.z_score >= 0
                            ? 'bg-warn/15 text-warn'
                            : 'bg-violet/15 text-violet'
                        }`}
                      >
                        z {item.z_score >= 0 ? '+' : ''}
                        {item.z_score.toFixed(1)}σ
                      </span>
                      <span className="text-slate-300">{item.insight}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
