/** @type {import('tailwindcss').Config} */
module.exports = {
  darkMode: "class",
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      animation: {
        "fade-in": "fadeIn 0.24s cubic-bezier(0.22, 1, 0.36, 1) both",
        "fade-up": "fadeUp 0.36s cubic-bezier(0.22, 1, 0.36, 1) both",
        "pop-in": "popIn 0.2s cubic-bezier(0.22, 1, 0.36, 1) both",
        "dot-pulse": "dotPulse 1.2s ease-in-out infinite",
        shake: "shake 0.36s cubic-bezier(0.36, 0.07, 0.19, 0.97) both",
      },
      keyframes: {
        fadeIn: {
          "0%": { opacity: "0" },
          "100%": { opacity: "1" },
        },
        fadeUp: {
          "0%": { opacity: "0", transform: "translateY(10px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        popIn: {
          "0%": { opacity: "0", transform: "scale(0.95) translateY(4px)" },
          "100%": { opacity: "1", transform: "scale(1) translateY(0)" },
        },
        dotPulse: {
          "0%, 80%, 100%": { opacity: "0.25", transform: "scale(0.8)" },
          "40%": { opacity: "1", transform: "scale(1)" },
        },
        shake: {
          "10%, 90%": { transform: "translateX(-2px)" },
          "20%, 80%": { transform: "translateX(4px)" },
          "30%, 50%, 70%": { transform: "translateX(-6px)" },
          "40%, 60%": { transform: "translateX(6px)" },
        },
      },
    },
  },
  plugins: [],
};
