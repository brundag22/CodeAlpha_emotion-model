/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#0B1120',
        panel: '#111827',
        raised: '#16213B',
        line: '#243044',
        accent: '#38BDF8',
        violet: '#A78BFA',
        good: '#34D399',
        warn: '#FBBF24',
        bad: '#F87171',
      },
      fontFamily: {
        sans: ['Inter', 'Segoe UI', 'system-ui', 'sans-serif'],
        mono: ['ui-monospace', 'Cascadia Code', 'Consolas', 'monospace'],
      },
      boxShadow: {
        glow: '0 0 24px rgba(56, 189, 248, 0.15)',
      },
    },
  },
  plugins: [],
}
