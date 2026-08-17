/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        /**
         * Cool neutrals. The page ground is a soft blue-grey rather than pure white:
         * an operator reads this screen for a whole shift, and #fff at plant-floor
         * brightness is fatiguing. Cards are true white so they lift off it.
         */
        steel: {
          ink: "#0B2233", // primary text — deep navy, not black
          body: "#4A6478",
          // 4.52:1 on white. Deliberately darker than a typical "muted" grey: this colour
          // carries the 10–11px section labels and stat captions, which sit below the
          // large-text threshold and so need full AA, not the 3:1 large-text allowance.
          muted: "#62798E",
          line: "#D6E3EE",
          "line-strong": "#B9CDDE",
          sunken: "#F5F9FC",
          ground: "#EEF4F9",
        },

        /** Light blue: interactive, system, "the machine is speaking". */
        azure: {
          50: "#F0F7FE",
          100: "#DCEDFC",
          200: "#BBDCF9",
          300: "#8AC5F4",
          400: "#52A8EC",
          500: "#1E8BDE", // fills, accents, chart series
          600: "#0F6FBC", // text on white (4.9:1 — AA)
          700: "#0B568F",
        },

        /**
         * Decision semantics, retuned for light backgrounds. Deliberately kept away from
         * the blue: azure means "system/interactive", these three mean "verdict". The
         * `text` shades all clear 4.5:1 on white so a status can be read as text, not
         * inferred from a colour chip alone.
         */
        pass: {
          text: "#077A5B",
          dot: "#0EA97B",
          bg: "#DFF5EC",
          line: "#93DCC4",
        },
        defer: {
          text: "#9A5B06",
          dot: "#E8930C",
          bg: "#FEF3DC",
          line: "#F5C778",
        },
        reject: {
          text: "#C0271F",
          dot: "#E03A30",
          bg: "#FDE7E5",
          line: "#F5A9A3",
        },

        /**
         * The image stage stays dark in a light UI, as in Lightroom, Capture One and
         * PACS viewers. Two reasons, both about judging the part rather than the chrome:
         * the inferno heatmap ramps from near-black, so on white its cool end disappears
         * and everything reads as hot; and a white surround shifts the perceived contrast
         * of the photograph itself.
         */
        stage: {
          DEFAULT: "#0E1720",
          line: "#22303C",
        },
      },
      fontFamily: {
        sans: ["Archivo Variable", "Archivo", "Segoe UI", "sans-serif"],
        mono: ["IBM Plex Mono", "Consolas", "ui-monospace", "monospace"],
      },
      boxShadow: {
        // Shadows tinted with the ground colour rather than neutral black, so cards sit
        // in the palette instead of on top of it.
        card: "0 1px 2px rgba(11, 34, 51, 0.04), 0 1px 3px rgba(11, 34, 51, 0.06)",
        lift: "0 2px 4px rgba(11, 34, 51, 0.05), 0 8px 20px -6px rgba(11, 34, 51, 0.12)",
        stage: "inset 0 0 0 1px rgba(255,255,255,0.04)",
      },
      borderRadius: {
        card: "10px",
      },
    },
  },
  plugins: [],
};
