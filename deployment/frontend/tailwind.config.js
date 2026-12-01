export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'media',
  theme: {
    extend: {
      fontFamily: {
        sans: [
          '-apple-system',
          'BlinkMacSystemFont',
          '"Plus Jakarta Sans"',
          '"Inter"',
          '"SF Pro Display"',
          '"SF Pro Text"',
          'system-ui',
          'sans-serif',
        ],
        mono: [
          'ui-monospace',
          '"SF Mono"',
          'SFMono-Regular',
          'Menlo',
          'Consolas',
          'monospace',
        ],
      },
      fontSize: {
        'hig-xl': ['34px', { lineHeight: '1.15', letterSpacing: '-0.025em', fontWeight: '700' }],
        'hig-lg': ['22px', { lineHeight: '1.25', letterSpacing: '-0.02em', fontWeight: '600' }],
        'hig-md': ['17px', { lineHeight: '1.4', letterSpacing: '-0.015em', fontWeight: '600' }],
        'hig-body': ['15px', { lineHeight: '1.55', letterSpacing: '-0.01em' }],
        'hig-sm': ['13px', { lineHeight: '1.4', letterSpacing: '-0.005em' }],
        'hig-xs': ['11px', { lineHeight: '1.3', letterSpacing: '0.01em' }],
      },
      colors: {
        hig: {
          bg: 'var(--hig-bg)',
          card: 'var(--hig-card)',
          subtle: 'var(--hig-subtle)',
          hover: 'var(--hig-hover)',
          text: 'var(--hig-text)',
          secondary: 'var(--hig-secondary)',
          accent: 'var(--hig-accent)',
          hairline: 'var(--hig-hairline)',
          green: '#34C759',
          orange: '#FF9F0A',
          red: '#FF3B30',
        },
      },
      borderRadius: {
        'hig-card': '24px',
        'hig-img': '20px',
        'hig-control': '14px',
      },
      boxShadow: {
        hig: 'var(--hig-shadow)',
        'hig-elevated': 'var(--hig-shadow-elevated)',
        'hig-glow': 'var(--hig-glow)',
      },
      transitionTimingFunction: {
        hig: 'cubic-bezier(0.4, 0, 0.2, 1)',
      },
      transitionDuration: {
        200: '200ms',
        400: '400ms',
        600: '600ms',
      },
    },
  },
  plugins: [],
};
