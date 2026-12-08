/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        accent: {
          DEFAULT: "#f97316",
          soft: "#fb923c",
          deep: "#ea580c",
        },
      },
      fontFamily: {
        display: ['"Inter"', "ui-sans-serif", "system-ui", "sans-serif"],
      },
      keyframes: {
        chunkIn: {
          "0%": { opacity: "0", transform: "scale(0.7) translateY(4px)" },
          "100%": { opacity: "1", transform: "scale(1) translateY(0)" },
        },
        splitPop: {
          "0%":   { opacity: "0", transform: "translateY(-10px) scale(0.4)" },
          "55%":  { opacity: "1", transform: "translateY(3px) scale(1.18)" },
          "80%":  { transform: "translateY(-1px) scale(0.97)" },
          "100%": { opacity: "1", transform: "translateY(0) scale(1)" },
        },
        popUp: {
          "0%":   { opacity: "0", transform: "translateY(24px) scale(0.5)" },
          "55%":  { opacity: "1", transform: "translateY(-4px) scale(1.12)" },
          "100%": { opacity: "1", transform: "translateY(0) scale(1)" },
        },
        bookFloat: {
          "0%":   { opacity: "0", transform: "translateY(10px) rotate(-15deg)" },
          "30%":  { opacity: "1" },
          "100%": { opacity: "0", transform: "translateY(-50px) rotate(20deg)" },
        },
        wiggle: {
          "0%, 100%": { transform: "rotate(-2deg)" },
          "50%":      { transform: "rotate(2deg)" },
        },
        sparkle: {
          "0%":   { opacity: "0", transform: "scale(0) rotate(0deg)" },
          "50%":  { opacity: "1", transform: "scale(1.2) rotate(180deg)" },
          "100%": { opacity: "0", transform: "scale(0) rotate(360deg)" },
        },
        pulseFlow: {
          "0%":   { left: "0%",   opacity: "0",   transform: "translateY(-50%) scale(0.6)" },
          "12%":  { opacity: "1", transform: "translateY(-50%) scale(1)" },
          "88%":  { opacity: "1", transform: "translateY(-50%) scale(1)" },
          "100%": { left: "100%", opacity: "0",   transform: "translateY(-50%) scale(0.6)" },
        },
        tokenPop: {
          "0%":   { opacity: "0", transform: "scale(0.4)" },
          "60%":  { opacity: "1", transform: "scale(1.2)" },
          "100%": { opacity: "1", transform: "scale(1)" },
        },
        stageGlow: {
          "0%, 100%": { boxShadow: "0 0 0 0 rgba(249, 115, 22, 0)" },
          "50%":      { boxShadow: "0 0 0 6px rgba(249, 115, 22, 0.25)" },
        },
      },
      animation: {
        chunkIn: "chunkIn 250ms ease-out",
        splitPop: "splitPop 420ms cubic-bezier(0.34, 1.56, 0.64, 1) backwards",
        popUp: "popUp 450ms cubic-bezier(0.34, 1.56, 0.64, 1) backwards",
        bookFloat: "bookFloat 1.4s ease-out infinite",
        wiggle: "wiggle 200ms ease-in-out",
        sparkle: "sparkle 700ms ease-out forwards",
        pulseFlow: "pulseFlow 700ms ease-in-out forwards",
        tokenPop: "tokenPop 280ms cubic-bezier(0.34, 1.56, 0.64, 1)",
        stageGlow: "stageGlow 700ms ease-in-out",
      },
    },
  },
  plugins: [],
};
