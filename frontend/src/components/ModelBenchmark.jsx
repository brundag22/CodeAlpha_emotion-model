import { useEffect, useState } from 'react'
import { fetchMetrics } from '../api.js'
import { emotionColor } from './LiveStudio.jsx'

const MODEL_ORDER = ['mlp', 'svm', 'random_forest', 'xgboost']

const MODEL_LABELS = {
  mlp: 'MLP (256, 128)',
  svm: 'SVM (RBF, C=5)',
  random_forest: 'Random Forest',
  xgboost: 'XGBoost',
}

function pct(value, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`
}

function ConfusionMatrix({ matrix, classes }) {
  const rowTotals = matrix.map((row) => row.reduce((a, b) => a + b, 0))
  return (
    <div className="overflow-x-auto">
      <table className="text-xs border-collapse">
        <thead>
          <tr>
            <th className="p-2 text-slate-500 font-normal text-left">
              true \ predicted
            </th>
            {classes.map((c) => (
              <th
                key={c}
                className="p-2 text-slate-400 font-medium capitalize text-center"
              >
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={classes[i]}>
              <th className="p-2 text-slate-400 font-medium capitalize text-left">
                {classes[i]}
              </th>
              {row.map((count, j) => {
                const share = rowTotals[i] ? count / rowTotals[i] : 0
                const isDiagonal = i === j
                return (
                  <td
                    key={j}
                    title={`${count} of ${rowTotals[i]} ${classes[i]} clips -> ${classes[j]}`}
                    className="p-2 text-center font-mono min-w-[3rem]"
                    style={{
                      backgroundColor: isDiagonal
                        ? `rgba(52, 211, 153, ${0.08 + 0.75 * share})`
                        : count > 0
                          ? `rgba(248, 113, 113, ${0.08 + 0.75 * share})`
                          : 'transparent',
                      color: share > 0.55 ? '#0B1120' : '#CBD5E1',
                      fontWeight: isDiagonal && count > 0 ? 600 : 400,
                    }}
                  >
                    {count}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function ModelBenchmark() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [selected, setSelected] = useState(null)

  useEffect(() => {
    fetchMetrics()
      .then((payload) => {
        setData(payload)
        setSelected(payload.best_model)
      })
      .catch((err) => setError(err.message))
  }, [])

  if (error) {
    return (
      <div className="panel border-bad/50 p-4 text-sm text-bad">{error}</div>
    )
  }
  if (!data) {
    return (
      <div className="panel p-6 text-center text-sm text-slate-400 animate-pulse">
        Loading benchmark...
      </div>
    )
  }

  const block = data.models[selected]
  const rows = MODEL_ORDER.filter((name) => data.models[name])

  return (
    <div className="space-y-6">
      {/* --------------------------------------------------- summary cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="panel p-4">
          <div className="card-title">Dataset</div>
          <div className="mt-1 text-lg font-semibold text-white capitalize">
            {data.dataset_mode.replace(/_/g, ' ')}
          </div>
          <div className="text-xs text-slate-500">
            {data.total_samples} clips · {data.classes.length} emotions
          </div>
        </div>
        <div className="panel p-4">
          <div className="card-title">Winner (CV macro-F1)</div>
          <div className="mt-1 text-lg font-semibold text-accent">
            {MODEL_LABELS[data.best_model] || data.best_model}
          </div>
          <div className="text-xs text-slate-500">
            {pct(data.models[data.best_model].cv_macro_f1_mean, 2)} mean
          </div>
        </div>
        <div className="panel p-4">
          <div className="card-title">Cross-validation</div>
          <div className="mt-1 text-lg font-semibold text-white">
            {data.cv.n_splits}-fold
          </div>
          <div className="text-xs text-slate-500">{data.cv.strategy}</div>
        </div>
        <div className="panel p-4">
          <div className="card-title">Training time</div>
          <div className="mt-1 text-lg font-semibold text-white">
            {data.training_seconds != null ? `${data.training_seconds}s` : 'n/a'}
          </div>
          <div className="text-xs text-slate-500">
            test split {data.split.test_clips} clips
          </div>
        </div>
      </div>

      <div className="panel p-2 text-xs text-slate-400">{data.cv.note}</div>

      {/* ------------------------------------------------------ model table */}
      <div className="panel overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs uppercase tracking-wider text-slate-500 border-b border-line">
              <th className="p-3">Model</th>
              <th className="p-3 text-right">CV macro-F1</th>
              <th className="p-3 text-right">Test acc</th>
              <th className="p-3 text-right">Test F1</th>
              <th className="p-3 text-right">Precision</th>
              <th className="p-3 text-right">Recall</th>
              <th className="p-3 text-right">CV fit s</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((name) => {
              const m = data.models[name]
              const isBest = name === data.best_model
              const isSelected = name === selected
              return (
                <tr
                  key={name}
                  onClick={() => setSelected(name)}
                  className={`cursor-pointer border-b border-line/60 transition-colors ${
                    isSelected ? 'bg-raised' : 'hover:bg-raised/60'
                  }`}
                >
                  <td className="p-3 font-medium text-slate-200">
                    {MODEL_LABELS[name] || name}
                    {isBest && (
                      <span className="chip bg-good/15 text-good ml-2">
                        BEST
                      </span>
                    )}
                  </td>
                  <td className="p-3 text-right font-mono">
                    {m.cv_macro_f1_mean.toFixed(4)}
                    <span className="text-slate-500">
                      ±{m.cv_macro_f1_std.toFixed(4)}
                    </span>
                  </td>
                  <td className="p-3 text-right font-mono">
                    {pct(m.test_accuracy, 2)}
                  </td>
                  <td className="p-3 text-right font-mono">
                    {pct(m.test_macro_f1, 2)}
                  </td>
                  <td className="p-3 text-right font-mono">
                    {pct(m.test_macro_precision, 2)}
                  </td>
                  <td className="p-3 text-right font-mono">
                    {pct(m.test_macro_recall, 2)}
                  </td>
                  <td className="p-3 text-right font-mono text-slate-400">
                    {m.fit_seconds ?? '-'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* ------------------------------------- confusion matrix + per class */}
      <div className="grid gap-6 lg:grid-cols-[1.4fr_1fr]">
        <div className="panel p-4">
          <div className="card-title mb-3">
            Confusion matrix - {MODEL_LABELS[selected]}
            <span className="text-slate-600 normal-case tracking-normal">
              {' '}
              (held-out test set)
            </span>
          </div>
          <ConfusionMatrix matrix={block.test_confusion_matrix} classes={data.classes} />
        </div>

        <div className="panel p-4">
          <div className="card-title mb-3">Per-class F1</div>
          <div className="space-y-2">
            {data.classes.map((name) => {
              const value = block.test_per_class_f1[name] ?? 0
              return (
                <div key={name} className="flex items-center gap-3 text-sm">
                  <span className="w-20 shrink-0 capitalize text-slate-400">
                    {name}
                  </span>
                  <div className="flex-1 h-3 bg-raised rounded overflow-hidden">
                    <div
                      className="h-full rounded"
                      style={{
                        width: `${(value * 100).toFixed(1)}%`,
                        backgroundColor: emotionColor(name),
                        opacity: 0.85,
                      }}
                    />
                  </div>
                  <span className="w-12 text-right font-mono text-xs">
                    {value.toFixed(3)}
                  </span>
                </div>
              )
            })}
          </div>
          <div className="mt-4 text-xs text-slate-500">
            CV folds:{' '}
            {block.cv_folds.map((v) => v.toFixed(3)).join(' · ')}
          </div>
        </div>
      </div>
    </div>
  )
}
