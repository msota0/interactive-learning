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
      },
      animation: {
        chunkIn: "chunkIn 250ms ease-out",
        splitPop: "splitPop 420ms cubic-bezier(0.34, 1.56, 0.64, 1) backwards",
        popUp: "popUp 450ms cubic-bezier(0.34, 1.56, 0.64, 1) backwards",
        bookFloat: "bookFloat 1.4s ease-out infinite",
        wiggle: "wiggle 200ms ease-in-out",
        sparkle: "sparkle 700ms ease-out forwards",
      },
    },
  },
  plugins: [],
};
