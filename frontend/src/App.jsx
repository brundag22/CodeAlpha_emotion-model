import { useEffect, useState } from 'react'
import LiveStudio from './components/LiveStudio.jsx'
import ModelBenchmark from './components/ModelBenchmark.jsx'
import BatchScoring from './components/BatchScoring.jsx'
import { fetchHealth } from './api.js'

const TABS = [
  { id: 'live', label: 'Live Studio', component: LiveStudio },
  { id: 'benchmark', label: 'Model Benchmark', component: ModelBenchmark },
  { id: 'batch', label: 'Batch Scoring', component: BatchScoring },
]

export default function App() {
  const [tab, setTab] = useState('live')
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState(null)

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch((err) => setHealthError(err.message))
  }, [])

  const Active = TABS.find((t) => t.id === tab).component
  const modelReady = health?.status === 'ok'

  return (
    <div className="min-h-screen">
      <header className="border-b border-line bg-panel/70 sticky top-0 z-10 backdrop-blur">
        <div className="mx-auto max-w-6xl px-4 py-4 flex flex-wrap items-center gap-4">
          <div>
            <h1 className="text-xl font-semibold text-white">
              VoiceSense <span className="text-accent">AI</span>
            </h1>
            <p className="text-xs text-slate-400">
              Speech emotion recognition - 100% local inference
            </p>
          </div>

          <nav className="flex gap-1 ml-auto">
            {TABS.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`px-3 py-1.5 rounded-lg text-sm transition-colors ${
                  tab === t.id
                    ? 'bg-accent text-ink font-medium'
                    : 'text-slate-300 hover:text-white hover:bg-raised'
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2 text-xs">
            {healthError ? (
              <span className="chip bg-bad/15 text-bad">API unreachable</span>
            ) : health ? (
              <>
                <span
                  className={`chip ${
                    modelReady ? 'bg-good/15 text-good' : 'bg-warn/15 text-warn'
                  }`}
                >
                  {modelReady ? 'model ready' : 'model missing'}
                </span>
                <span className="text-slate-500">
                  {health.model_name ? `${health.model_name}` : 'train first'}
                </span>
              </>
            ) : (
              <span className="text-slate-500">connecting...</span>
            )}
          </div>
        </div>

        {!modelReady && health && (
          <div className="bg-warn/10 border-t border-warn/30 text-warn text-xs">
            <div className="mx-auto max-w-6xl px-4 py-2">
              {health.detail ||
                'Train the model with `py ml/train.py` to enable predictions.'}
            </div>
          </div>
        )}
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6">
        <Active />
      </main>

      <footer className="mx-auto max-w-6xl px-4 pb-8 text-center text-xs text-slate-600">
        Audio never leaves this machine - features, model and explanations all
        run locally.
      </footer>
    </div>
  )
}
