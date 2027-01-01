/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "-apple-system", "sans-serif"],
        serif: ["var(--font-newsreader)", "Georgia", "Cambria", "serif"],
        mono: ["var(--font-jetbrains)", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        claude: {
          bg: "#f7f5f0",
          surface: "#fcfbf8",
          ink: "#1f1e1b",
          muted: "#6b685f",
          border: "#e6e2d8",
          accent: "#d97757",
          "accent-dark": "#c15f3c",
        },
      },
      animation: {
        "fade-up": "fadeUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both",
        "fade-in": "fadeIn 0.3s ease-out both",
        "scale-in": "scaleIn 0.28s cubic-bezier(0.22, 1, 0.36, 1) both",
        "orb-drift": "orbDrift 18s ease-in-out infinite alternate",
        "orb-drift-slow": "orbDrift 24s ease-in-out infinite alternate-reverse",
        "liquid-pulse": "liquidPulse 2.2s ease-in-out infinite",
      },
      keyframes: {
        fadeUp: {
          "0%": { opacity: "0", transform: "translateY(12px) scale(0.99)" },
          "100%": { opacity: "1", transform: "translateY(0) scale(1)" },
        },
        fadeIn: {
          "0%": { opacity: "0" },
          "100%": { opacity: "1" },
        },
        scaleIn: {
          "0%": { opacity: "0", transform: "scale(0.96) translateY(8px)" },
          "100%": { opacity: "1", transform: "scale(1) translateY(0)" },
        },
        orbDrift: {
          "0%": { transform: "translate(0px, 0px) scale(1) rotate(0deg)", borderRadius: "58% 42% 55% 45% / 45% 58% 42% 55%" },
          "50%": { transform: "translate(28px, -18px) scale(1.06) rotate(4deg)", borderRadius: "44% 56% 42% 58% / 58% 42% 56% 44%" },
          "100%": { transform: "translate(-18px, 22px) scale(0.98) rotate(-3deg)", borderRadius: "52% 48% 60% 40% / 48% 52% 44% 56%" },
        },
        liquidPulse: {
          "0%, 100%": { transform: "scale(1)", opacity: "0.7" },
          "50%": { transform: "scale(1.18)", opacity: "1" },
        },
      },
    },
  },
  plugins: [],
};
