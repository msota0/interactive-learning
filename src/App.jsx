import React, { useState, useMemo, useEffect, useRef, useCallback, useLayoutEffect } from "react";
import { createPortal } from "react-dom";
import {
  pipeline,
  env,
  TextStreamer,
  LogitsProcessor,
  AutoTokenizer,
} from "@huggingface/transformers";

// Cache models in IndexedDB so the second load is instant.
env.allowLocalModels = false;
env.useBrowserCache = true;

// ════════════════════════════════════════════════════════════════════════════
// SECTION 1 — TOKENIZATION DATA
// ════════════════════════════════════════════════════════════════════════════

const CHUNK_TABLE = {
  strawberries: ["straw", "berries"],
  strawberry: ["straw", "berry"],
  unbelievable: ["un", "believ", "able"],
  pineapple: ["pine", "apple"],
  watermelon: ["water", "melon"],
  spaghetti: ["spag", "hetti"],
  chocolate: ["choco", "late"],
  breakfast: ["break", "fast"],
  understand: ["under", "stand"],
  understanding: ["under", "stand", "ing"],
  wonderful: ["wonder", "ful"],
  happiness: ["happi", "ness"],
  beautiful: ["beauti", "ful"],
  cheeseburger: ["cheese", "burger"],
  basketball: ["basket", "ball"],
  helicopter: ["heli", "copter"],
  butterfly: ["butter", "fly"],
  rainbow: ["rain", "bow"],
  sunshine: ["sun", "shine"],
  computer: ["comp", "uter"],
  internet: ["inter", "net"],
  airplane: ["air", "plane"],
  birthday: ["birth", "day"],
  homework: ["home", "work"],
  weekend: ["week", "end"],
  fireworks: ["fire", "works"],
  jellyfish: ["jelly", "fish"],
  hopscotch: ["hop", "scotch"],
};

const COMMON_WORDS = new Set([
  "i", "a", "an", "the", "is", "am", "are", "was", "were", "be", "been",
  "do", "does", "did", "have", "has", "had", "and", "or", "but", "if",
  "to", "of", "in", "on", "at", "by", "for", "with", "from", "as", "so",
  "we", "you", "he", "she", "it", "they", "me", "us", "him", "her", "them",
  "my", "your", "his", "our", "their", "this", "that", "these", "those",
  "love", "like", "want", "see", "know", "think", "eat", "eating", "go",
  "going", "make", "made", "say", "said", "tell", "told", "get", "got",
  "good", "bad", "big", "small", "old", "new", "fast", "slow", "hot",
  "cold", "fun", "cool", "nice", "best", "worst", "more", "less", "very",
  "really", "just", "still", "yet", "now", "then", "here", "there", "when",
  "where", "why", "how", "what", "who", "which",
  "cat", "dog", "fish", "bird", "tree", "house", "car", "book", "food",
  "water", "fire", "sun", "moon", "star", "rain", "snow", "wind", "earth",
  "sky", "sea", "river", "mountain", "city", "road", "park", "school",
]);

function tokenize(text) {
  const pieces = text.match(/[A-Za-z']+|[.,!?;:]/g) || [];
  const out = [];
  for (const raw of pieces) {
    if (/^[.,!?;:]$/.test(raw)) {
      out.push({ text: raw, kind: "punct" });
      continue;
    }
    const lower = raw.toLowerCase();
    if (CHUNK_TABLE[lower]) {
      const parts = CHUNK_TABLE[lower];
      const first = raw[0] === raw[0].toUpperCase()
        ? parts[0][0].toUpperCase() + parts[0].slice(1)
        : parts[0];
      out.push({ text: first, kind: "chunk" });
      for (let i = 1; i < parts.length; i++) out.push({ text: parts[i], kind: "chunk" });
    } else if (COMMON_WORDS.has(lower)) {
      out.push({ text: raw, kind: "word" });
    } else {
      if (raw.length <= 4) out.push({ text: raw, kind: "word" });
      else splitUnknown(raw).forEach((p) => out.push({ text: p, kind: "chunk" }));
    }
  }
  return out;
}

function splitUnknown(word) {
  const parts = [];
  let buf = "";
  for (let i = 0; i < word.length; i++) {
    buf += word[i];
    if (buf.length >= 3 && i < word.length - 2) {
      const next = word[i + 1] || "";
      if (/[aeiouAEIOU]/.test(buf[buf.length - 1]) && /[^aeiouAEIOU]/.test(next)) {
        parts.push(buf);
        buf = "";
      } else if (buf.length >= 4) {
        parts.push(buf);
        buf = "";
      }
    }
  }
  if (buf) parts.push(buf);
  return parts.length ? parts : [word];
}

const CHUNK_PALETTE = [
  "bg-amber-100 text-amber-900 border-amber-200",
  "bg-rose-100 text-rose-900 border-rose-200",
  "bg-teal-100 text-teal-900 border-teal-200",
  "bg-violet-100 text-violet-900 border-violet-200",
  "bg-sky-100 text-sky-900 border-sky-200",
  "bg-lime-100 text-lime-900 border-lime-200",
];

// Mirrors the tokenize() decision tree so the caption picks the same chunks the
// user actually sees on screen (bug fix: previously it claimed "eating" was 2
// chunks because it skipped the COMMON_WORDS check).
function chunksFor(word) {
  const lower = word.toLowerCase();
  if (CHUNK_TABLE[lower]) return CHUNK_TABLE[lower];
  if (COMMON_WORDS.has(lower)) return [word];
  if (lower.length <= 4) return [word];
  return splitUnknown(word);
}

// Words the auto-demo cycles through — chosen because the splits are surprising.
const DEMO_WORDS = [
  { whole: "strawberries", chunks: ["straw", "berries"] },
  { whole: "unbelievable", chunks: ["un", "believ", "able"] },
  { whole: "pineapple", chunks: ["pine", "apple"] },
  { whole: "watermelon", chunks: ["water", "melon"] },
  { whole: "basketball", chunks: ["basket", "ball"] },
  { whole: "happiness", chunks: ["happi", "ness"] },
];

function sizeLabel(count) {
  if (count === 0)  return { emoji: "✨", desc: "type something to start" };
  if (count <= 5)   return { emoji: "🤏", desc: "tiny — shorter than a tweet" };
  if (count <= 15)  return { emoji: "📝", desc: "short — about a tweet" };
  if (count <= 40)  return { emoji: "📄", desc: "medium — a short paragraph" };
  if (count <= 100) return { emoji: "📑", desc: "long — a few paragraphs" };
  return { emoji: "📚", desc: "very long — page-length" };
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 2 — NEXT-WORD PREDICTIONS
// ════════════════════════════════════════════════════════════════════════════

const STARTING_WORDS = ["The", "best", "part", "of", "pizza", "is", "the"];

const PREDICTIONS = {
  the: [
    { word: "cheese",    p: 45 },
    { word: "crust",     p: 22 },
    { word: "sauce",     p: 15 },
    { word: "toppings",  p: 12 },
    { word: "flavor",    p: 6 },
  ],
  cheese: [
    { word: "and",       p: 35 },
    { word: "melting",   p: 22 },
    { word: "with",      p: 18 },
    { word: "on",        p: 15 },
    { word: "—",         p: 10 },
  ],
  crust: [
    { word: "because",   p: 30 },
    { word: "with",      p: 25 },
    { word: "and",       p: 20 },
    { word: "—",         p: 15 },
    { word: "that",      p: 10 },
  ],
  sauce: [
    { word: "and",       p: 32 },
    { word: "with",      p: 25 },
    { word: "made",      p: 18 },
    { word: "because",   p: 15 },
    { word: "of",        p: 10 },
  ],
  toppings: [
    { word: "you",       p: 35 },
    { word: "and",       p: 25 },
    { word: "like",      p: 18 },
    { word: "because",   p: 12 },
    { word: "that",      p: 10 },
  ],
  flavor: [
    { word: "of",        p: 40 },
    { word: "that",      p: 22 },
    { word: "—",         p: 18 },
    { word: "you",       p: 12 },
    { word: "and",       p: 8 },
  ],
  and: [
    { word: "the",       p: 38 },
    { word: "a",         p: 22 },
    { word: "some",      p: 18 },
    { word: "fresh",     p: 12 },
    { word: "extra",     p: 10 },
  ],
  with: [
    { word: "extra",     p: 32 },
    { word: "fresh",     p: 25 },
    { word: "a",         p: 20 },
    { word: "lots",      p: 15 },
    { word: "the",       p: 8 },
  ],
  on: [
    { word: "top",       p: 42 },
    { word: "the",       p: 28 },
    { word: "a",         p: 15 },
    { word: "every",     p: 10 },
    { word: "your",      p: 5 },
  ],
  melting: [
    { word: "into",      p: 38 },
    { word: "all",       p: 22 },
    { word: "perfectly", p: 18 },
    { word: "over",      p: 12 },
    { word: "down",      p: 10 },
  ],
  extra: [
    { word: "cheese",    p: 40 },
    { word: "sauce",     p: 22 },
    { word: "toppings",  p: 18 },
    { word: "pepperoni", p: 12 },
    { word: "everything",p: 8 },
  ],
  fresh: [
    { word: "basil",     p: 32 },
    { word: "tomatoes",  p: 25 },
    { word: "out",       p: 18 },
    { word: "from",      p: 15 },
    { word: "mozzarella",p: 10 },
  ],
  a: [
    { word: "little",    p: 28 },
    { word: "bit",       p: 22 },
    { word: "lot",       p: 20 },
    { word: "perfect",   p: 18 },
    { word: "warm",      p: 12 },
  ],
  top: [
    { word: "of",        p: 65 },
    { word: ".",         p: 15 },
    { word: "and",       p: 10 },
    { word: "with",      p: 6 },
    { word: "—",         p: 4 },
  ],
  of: [
    { word: "the",       p: 45 },
    { word: "a",         p: 22 },
    { word: "every",     p: 15 },
    { word: "all",       p: 10 },
    { word: "your",      p: 8 },
  ],
};

const FALLBACK_PREDICTIONS = [
  { word: "the",  p: 28 },
  { word: "and",  p: 22 },
  { word: "a",    p: 18 },
  { word: "of",   p: 16 },
  { word: "to",   p: 16 },
];

function predictionsFor(words) {
  const last = words[words.length - 1]?.toLowerCase().replace(/[.,!?;:—]/g, "");
  return PREDICTIONS[last] || FALLBACK_PREDICTIONS;
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 3 — CREATIVITY DIAL OUTPUTS
// ════════════════════════════════════════════════════════════════════════════

const PROMPTS = [
  { id: "moon",   label: "Write a poem about the moon" },
  { id: "door",   label: "Finish the story: The door creaked open and…" },
  { id: "dragon", label: "Describe a dragon" },
];

const CREATIVE_OUTPUTS = {
  moon: {
    0: "The moon is round.\nThe moon is bright.\nThe moon shines in the night.",
    1: "Silver moon hangs in the sky,\nwatching as the world goes by.\nQuiet light through window panes,\nlulling all the world to sleep.",
    2: "O luminous biscuit of the cosmic sea,\nyou tug at my marrow like a grandmother's gossip,\nspilling milk-light onto the rooftops of forgotten dogs.",
  },
  door: {
    0: "…a man walked in. He sat down at the table. He drank some tea. Then he left.",
    1: "…a tall stranger stepped inside, brushing rain from his coat. He looked around the room as if searching for someone, then his eyes met mine and he smiled, just a little.",
    2: "…out tumbled a marching band of philosophical raccoons, each clutching a tiny umbrella made of regret. The leader bowed and asked if I had any questions about Tuesday.",
  },
  dragon: {
    0: "A dragon is big. It has wings. It can breathe fire. Dragons are scary.",
    1: "An ancient dragon with emerald scales and amber eyes circled the mountain peak, smoke curling from its nostrils as it surveyed the kingdom below.",
    2: "The dragon was nine arguments tall and wore the color of forgotten Sundays; its breath smelled of warm pennies and the kind of music that only exists in cousins' dreams.",
  },
};

const DIAL_LABELS = ["Boring", "Just right", "Wild"];
const DIAL_DESCRIPTIONS = [
  "It picks the most obvious next word every time.",
  "Mostly the obvious word — but sometimes a fun one.",
  "It takes risks. It might pick the 50th most likely word.",
];

// 5 candidate next-words for the example "I love eating ___" mini-viz
const DIAL_DEMO_WORDS = ["pizza", "cake", "cookies", "vegetables", "octopus"];
const DIAL_DEMO_LOGITS = [4.2, 3.0, 2.3, 1.6, 0.6];

function distributionForDial(position) {
  const temp = position === 0 ? 0.3 : position === 1 ? 1.0 : 2.5;
  const scaled = DIAL_DEMO_LOGITS.map((l) => l / temp);
  const max = Math.max(...scaled);
  const exps = scaled.map((l) => Math.exp(l - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return DIAL_DEMO_WORDS.map((w, i) => ({ word: w, p: (exps[i] / sum) * 100 }));
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 4 — TRAINING STAGES
// ════════════════════════════════════════════════════════════════════════════

const TRAINING_STAGES = [
  { threshold: 0,
    label: "Untrained",
    output: "kfjdsl wpqe banana the the zzzqp mlrt the and",
    note: "Random gibberish — the model has no idea what English looks like." },
  { threshold: 18,
    label: "Read 1 thousand sentences",
    output: "the cat the on mat the and the run jump the",
    note: "Real words appear — but no grammar yet." },
  { threshold: 40,
    label: "Read 100 thousand sentences",
    output: "cat sat the mat on. dog run park. the bird fly.",
    note: "Words clump into short patterns. Almost grammar." },
  { threshold: 65,
    label: "Read 1 million sentences",
    output: "The cat sat on the mat.",
    note: "Grammar works. Sentences are short, plain, and correct." },
  { threshold: 88,
    label: "Read 1 billion sentences",
    output: "The cat sat gracefully on the windowsill, watching birds outside.",
    note: "It's read so much that its sentences feel natural and rich." },
];

function stageFor(value) {
  let s = TRAINING_STAGES[0];
  for (const stage of TRAINING_STAGES) {
    if (value >= stage.threshold) s = stage;
  }
  return s;
}

function fmtSentenceCount(n) {
  if (n === 0) return "0";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " billion";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + " million";
  if (n >= 1e3) return Math.round(n / 1e3) + " thousand";
  return Math.round(n).toLocaleString();
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 5 — PROMPT LAB (drag-style stacked instructions)
// ════════════════════════════════════════════════════════════════════════════

const LAB_QUESTIONS = [
  {
    id: "sky",
    label: "Tell me about the sky",
    base: "The sky is the air above the earth. It looks blue because sunlight scatters through tiny particles. At night you can see stars and the moon.",
  },
  {
    id: "pizza",
    label: "How do you make pizza?",
    base: "You stretch the dough into a flat circle. You spread sauce and cheese on top. Then you bake it in a hot oven until the crust is golden.",
  },
  {
    id: "dogs",
    label: "Why are dogs good?",
    base: "Dogs are loyal companions. They love their humans without asking for much in return. They have soft fur and wagging tails that make people smile.",
  },
];

const PERSONA_BLOCKS = [
  {
    id: "pirate",
    category: "Persona",
    label: "Pirate",
    emoji: "🏴‍☠️",
    transform: (t) =>
      "Arrr — " +
      t
        .replace(/\bis\b/gi, "be")
        .replace(/\bare\b/gi, "be")
        .replace(/\byou\b/gi, "ye")
        .replace(/\byour\b/gi, "yer"),
  },
  {
    id: "chef",
    category: "Persona",
    label: "Italian Chef",
    emoji: "👨‍🍳",
    transform: (t) =>
      "Mamma mia — " + t + " Bellissimo, just-a like nonna used to make!",
  },
  {
    id: "robot",
    category: "Persona",
    label: "Robot",
    emoji: "🤖",
    transform: (t) =>
      "BEEP BOOP — " + t.replace(/\. /g, ". *WHIRR* ") + " END TRANSMISSION.",
  },
  {
    id: "kid",
    category: "Persona",
    label: "5-year-old",
    emoji: "👶",
    transform: (t) =>
      "Um, like — " + t.toLowerCase().replace(/\. /g, "... and... ") + " yeah!",
  },
  {
    id: "shakespeare",
    category: "Persona",
    label: "Shakespeare",
    emoji: "📜",
    transform: (t) =>
      "Hark — " +
      t
        .replace(/\byou\b/gi, "thou")
        .replace(/\bare\b/gi, "art")
        .replace(/\byour\b/gi, "thy") +
      " Forsooth.",
  },
];

const TONE_BLOCKS = [
  {
    id: "excited",
    category: "Tone",
    label: "Excited",
    emoji: "🤩",
    transform: (t) => t.replace(/\./g, "!") + " SO COOL!!",
  },
  {
    id: "bored",
    category: "Tone",
    label: "Bored",
    emoji: "😴",
    transform: (t) => t + "... whatever.",
  },
  {
    id: "friendly",
    category: "Tone",
    label: "Friendly",
    emoji: "😊",
    transform: (t) =>
      "Hey friend, " + t.charAt(0).toLowerCase() + t.slice(1) + " Hope that helps!",
  },
  {
    id: "grumpy",
    category: "Tone",
    label: "Grumpy",
    emoji: "😤",
    transform: (t) =>
      "Look, " + t.charAt(0).toLowerCase() + t.slice(1) + " Now leave me alone.",
  },
];

const CONSTRAINT_BLOCKS = [
  {
    id: "one-sentence",
    category: "Constraint",
    label: "One sentence only",
    emoji: "1️⃣",
    transform: (t) => {
      const m = t.match(/^[^.!?]*[.!?]/);
      return m ? m[0] : t;
    },
  },
  {
    id: "all-caps",
    category: "Constraint",
    label: "ALL CAPS",
    emoji: "🔠",
    transform: (t) => t.toUpperCase(),
  },
  {
    id: "emojis",
    category: "Constraint",
    label: "Add emojis",
    emoji: "✨",
    transform: (t) =>
      t.replace(/\. /g, ". ✨ ").replace(/! /g, "! 🎉 ").replace(/\? /g, "? 🤔 "),
  },
  {
    id: "rhyme",
    category: "Constraint",
    label: "Make it rhyme",
    emoji: "🎵",
    transform: (t) => t + " ...and that's the rhyme that fits the time.",
  },
  {
    id: "short",
    category: "Constraint",
    label: "Keep it short",
    emoji: "✂️",
    transform: (t) => {
      const words = t.split(/\s+/);
      return words.length > 12 ? words.slice(0, 12).join(" ") + "..." : t;
    },
  },
];

const ALL_BLOCKS = [...PERSONA_BLOCKS, ...TONE_BLOCKS, ...CONSTRAINT_BLOCKS];

const BLOCK_GROUPS = [
  { name: "Persona",    emoji: "🎭", note: "how the model speaks",  blocks: PERSONA_BLOCKS },
  { name: "Tone",       emoji: "🎵", note: "what mood it's in",     blocks: TONE_BLOCKS },
  { name: "Constraint", emoji: "📐", note: "rules it has to follow",blocks: CONSTRAINT_BLOCKS },
];

// ════════════════════════════════════════════════════════════════════════════
// MAIN APP
// ════════════════════════════════════════════════════════════════════════════

export default function App() {
  const [tab, setTab] = useState("basics");

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, [tab]);

  return (
    <div className="min-h-screen bg-stone-50 text-stone-800">
      <Header />
      <TabNav tab={tab} setTab={setTab} />
      <main className="max-w-3xl mx-auto px-4 sm:px-6 py-8 sm:py-12 space-y-10">
        {tab === "basics" && (
          <>
            <Section1Tokens />
            <Section2Predict />
            <Section3Creativity />
            <Section4Training />
            <Recap />
          </>
        )}
        {tab === "lab" && <Section5PromptLab />}
        {tab === "hood" && <Section6UnderTheHood />}
      </main>
      <footer className="max-w-3xl mx-auto px-4 sm:px-6 pb-12 text-center text-stone-500 text-sm">
        Made to be playful, not exact. Real models are bigger and weirder.
      </footer>
    </div>
  );
}

function TabNav({ tab, setTab }) {
  const tabs = [
    { id: "basics", label: "Basics",         emoji: "🌱" },
    { id: "lab",    label: "Prompt Lab",     emoji: "🧪" },
    { id: "hood",   label: "Under the Hood", emoji: "🔧" },
  ];
  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 mt-6 mb-2 flex justify-center">
      <div className="inline-flex bg-stone-100 rounded-full p-1 border border-stone-200 shadow-sm">
        {tabs.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`px-5 py-2 rounded-full text-sm font-semibold transition ${
              tab === t.id
                ? "bg-white text-accent-deep shadow"
                : "text-stone-500 hover:text-stone-800"
            }`}
          >
            <span className="mr-1.5">{t.emoji}</span>
            {t.label}
          </button>
        ))}
      </div>
    </div>
  );
}

function Header() {
  return (
    <header className="max-w-3xl mx-auto px-4 sm:px-6 pt-10 sm:pt-16 pb-2 text-center">
      <div className="inline-block bg-accent text-white text-xs font-medium tracking-wider uppercase px-3 py-1 rounded-full mb-4">
        a 5-minute tour
      </div>
      <h1 className="text-3xl sm:text-5xl font-bold text-stone-900 leading-tight">
        How does ChatGPT <span className="text-accent">actually</span> work?
      </h1>
      <p className="mt-4 text-lg text-stone-600 max-w-xl mx-auto">
        Drag, type, hover — every knob changes something live. No code, no math.
      </p>
    </header>
  );
}

function SectionCard({ tint, number, eyebrow, title, intro, children }) {
  return (
    <section className={`rounded-3xl border ${tint} p-6 sm:p-8 shadow-sm`}>
      <div className="flex items-baseline gap-3 mb-1">
        <span className="text-stone-400 font-mono text-sm">0{number}</span>
        <span className="uppercase tracking-wider text-xs text-stone-500 font-semibold">
          {eyebrow}
        </span>
      </div>
      <h2 className="text-2xl sm:text-3xl font-bold text-stone-900 mb-3">{title}</h2>
      <p className="text-stone-700 mb-6 leading-relaxed">{intro}</p>
      {children}
    </section>
  );
}

function Caption({ children }) {
  return (
    <div className="mt-5 p-4 rounded-2xl bg-white/70 border border-stone-200 text-stone-700 text-[15px] leading-relaxed">
      <span className="font-semibold text-stone-900">What just happened? </span>
      {children}
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 1 — TOKENS
// ════════════════════════════════════════════════════════════════════════════

function Section1Tokens() {
  const [text, setText] = useState("I love eating strawberries");
  const tokens = useMemo(() => tokenize(text), [text]);
  const chunkCount = tokens.filter((t) => t.kind !== "punct").length;
  const sz = sizeLabel(chunkCount);

  const caption = useMemo(() => {
    const words = text.match(/[A-Za-z']+/g) || [];
    let best = null;
    let bestParts = 0;
    for (const w of words) {
      const parts = chunksFor(w);
      if (parts.length > bestParts) {
        bestParts = parts.length;
        best = w;
      }
    }
    if (best && bestParts > 1) {
      const parts = chunksFor(best);
      return (
        <>
          See how <strong>"{best}"</strong> became {bestParts} chunks (
          <span className="font-mono text-accent-deep">{parts.join(" + ")}</span>
          )? The model never sees a whole word — it sees these pieces. Try
          typing other long words like "unbelievable" or "pineapple."
        </>
      );
    }
    return (
      <>
        Most short words stay whole. Longer ones get split into pieces. Try
        typing <strong>"strawberries"</strong> or <strong>"unbelievable"</strong>{" "}
        to see chunks appear.
      </>
    );
  }, [text]);

  return (
    <SectionCard
      tint="bg-amber-50 border-amber-200"
      number={1}
      eyebrow="how it reads"
      title="It reads in chunks, not words"
      intro="Before ChatGPT can do anything with your message, it splits text into little pieces called tokens. Watch this happen below."
    >
      <SplittingDemo />

      <label className="block text-sm font-medium text-stone-600 mb-2 mt-2">
        Now try it yourself — type any word:
      </label>
      <input
        type="text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        className="w-full bg-white border-2 border-amber-200 focus:border-accent rounded-2xl px-4 py-3 text-lg text-stone-900 outline-none transition"
        placeholder="Try a long word like 'unbelievable'"
      />

      {/* Live size badge */}
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <div
          key={chunkCount}
          className="bg-white rounded-full px-4 py-2 border-2 border-amber-300 flex items-center gap-2 shadow-sm animate-chunkIn"
        >
          <span className="text-xl">{sz.emoji}</span>
          <span className="font-bold text-stone-900 text-lg">{chunkCount}</span>
          <span className="text-stone-500 text-sm">chunks</span>
        </div>
        <span className="text-sm text-stone-600 italic">{sz.desc}</span>
      </div>

      {/* Chunks — each pops in with a staggered "split" animation */}
      <div className="mt-5 flex flex-wrap gap-2 min-h-[3rem] items-center">
        {tokens.length === 0 && (
          <span className="text-stone-400 italic">…your chunks will appear here</span>
        )}
        {tokens.map((t, i) => {
          if (t.kind === "punct") {
            return (
              <span key={`p-${i}-${t.text}`} className="text-stone-500 font-mono text-lg">
                {t.text}
              </span>
            );
          }
          const color = CHUNK_PALETTE[i % CHUNK_PALETTE.length];
          return (
            <span
              key={`${i}-${t.text}`}
              className={`inline-block px-3 py-1.5 rounded-xl border font-mono text-base shadow-sm ${color} animate-splitPop`}
              style={{ animationDelay: `${i * 45}ms` }}
            >
              {t.text}
            </span>
          );
        })}
      </div>

      <Caption>{caption}</Caption>
    </SectionCard>
  );
}

// Auto-cycling demo: shows a long word as ONE intact word, then visibly
// splitting into colored chunks (gap opens, padding grows, colors fade in).
function SplittingDemo() {
  const [wordIdx, setWordIdx] = useState(0);

  useEffect(() => {
    const t = setTimeout(
      () => setWordIdx((i) => (i + 1) % DEMO_WORDS.length),
      4200
    );
    return () => clearTimeout(t);
  }, [wordIdx]);

  const word = DEMO_WORDS[wordIdx];

  return (
    <div className="bg-white rounded-2xl border-2 border-amber-300 p-5 sm:p-6 mb-5 shadow-sm">
      <div className="text-xs uppercase tracking-wider text-stone-500 mb-4 text-center">
        ✂️ Watch how the model splits a long word
      </div>
      <DemoWord key={word.whole} word={word} />
      <div className="mt-3 flex justify-center gap-1.5">
        {DEMO_WORDS.map((_, i) => (
          <span
            key={i}
            className={`h-1.5 rounded-full transition-all duration-300 ${
              i === wordIdx ? "w-6 bg-accent" : "w-1.5 bg-stone-300"
            }`}
          />
        ))}
      </div>
    </div>
  );
}

function DemoWord({ word }) {
  const [phase, setPhase] = useState("intact"); // "intact" | "split"

  useEffect(() => {
    const t = setTimeout(() => setPhase("split"), 1300);
    return () => clearTimeout(t);
  }, []);

  const isSplit = phase === "split";

  return (
    <div className="space-y-3">
      <div
        className="flex justify-center items-center transition-all ease-out duration-700"
        style={{ gap: isSplit ? "10px" : "0px" }}
      >
        {word.chunks.map((c, i) => {
          const color = CHUNK_PALETTE[i % CHUNK_PALETTE.length];
          return (
            <React.Fragment key={`${word.whole}-${i}`}>
              {/* Brief "snip" line at the split point, fades during split */}
              {i > 0 && (
                <span
                  aria-hidden
                  className={`w-px self-stretch transition-all duration-700 ${
                    isSplit ? "bg-transparent" : "bg-stone-300/60"
                  }`}
                  style={{ height: "2.5rem", marginLeft: "-1px" }}
                />
              )}
              <span
                className={`text-3xl sm:text-4xl font-mono font-bold border-2 transition-all duration-700 ease-out ${
                  isSplit
                    ? `px-3 py-2 rounded-xl shadow-sm ${color}`
                    : "px-0 py-2 text-stone-800 border-transparent bg-transparent rounded-xl"
                }`}
              >
                {c}
              </span>
            </React.Fragment>
          );
        })}
      </div>
      <div className="text-center text-sm text-stone-600 italic min-h-[1.5em] transition-opacity duration-300">
        {isSplit ? (
          <>
            One word to you — but{" "}
            <strong>{word.chunks.length} chunks</strong> to the model.
          </>
        ) : (
          <>
            "<span className="font-mono">{word.whole}</span>" looks like one
            word…
          </>
        )}
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 2 — PREDICT (live, hover preview)
// ════════════════════════════════════════════════════════════════════════════

function Section2Predict() {
  const [words, setWords] = useState(STARTING_WORDS);
  const [hovered, setHovered] = useState(null);

  const preds = useMemo(() => predictionsFor(words), [words]);

  const pickWord = (w) => setWords((prev) => [...prev, w]);
  const reset = () => setWords(STARTING_WORDS);

  return (
    <SectionCard
      tint="bg-teal-50 border-teal-200"
      number={2}
      eyebrow="what it actually does"
      title="It guesses the next word, one at a time"
      intro="Hover any guess to see what the sentence would look like. Click to add it — the next round of guesses updates instantly."
    >
      {/* The growing sentence — new words pop up from below */}
      <div className="bg-white rounded-2xl border border-teal-200 p-5 text-xl sm:text-2xl leading-relaxed min-h-[4rem]">
        {words.map((w, i) => {
          const isNew = i >= STARTING_WORDS.length;
          return (
            <React.Fragment key={`w-${i}-${w}`}>
              <span
                className={
                  isNew
                    ? "inline-block text-accent-deep font-semibold animate-popUp"
                    : "text-stone-800"
                }
              >
                {w}
              </span>
              {i < words.length - 1 ? " " : ""}
            </React.Fragment>
          );
        })}
        {hovered ? (
          <span className="ml-2 text-accent-soft italic transition-opacity duration-200">
            {hovered}
          </span>
        ) : (
          <span className="inline-block ml-2 text-stone-300">___</span>
        )}
      </div>

      {/* Always-visible predictions */}
      <div className="mt-5">
        <div className="flex items-center justify-between mb-3">
          <span className="text-sm text-stone-600 font-medium">
            ⬇ Top 5 guesses for the next word — hover or tap to preview, click to add
          </span>
          {words.length > STARTING_WORDS.length && (
            <button
              onClick={reset}
              className="text-sm text-stone-500 hover:text-stone-800 underline underline-offset-2"
            >
              start over
            </button>
          )}
        </div>
        <div className="space-y-2">
          {preds.map((pred) => {
            const isHovered = hovered === pred.word;
            return (
              <button
                key={pred.word}
                onClick={() => pickWord(pred.word)}
                onMouseEnter={() => setHovered(pred.word)}
                onMouseLeave={() => setHovered(null)}
                onTouchStart={() => setHovered(pred.word)}
                className="w-full text-left group"
              >
                <div className="flex items-center gap-3">
                  <div
                    className={`w-24 sm:w-32 flex-shrink-0 font-mono transition ${
                      isHovered
                        ? "text-accent-deep font-semibold"
                        : "text-stone-800"
                    }`}
                  >
                    "{pred.word}"
                  </div>
                  <div className="flex-1 h-9 bg-white rounded-lg overflow-hidden border border-teal-100 relative">
                    <div
                      className={`h-full bar-fill transition-colors duration-200 ${
                        isHovered
                          ? "bg-gradient-to-r from-accent-soft to-accent"
                          : "bg-gradient-to-r from-teal-300 to-teal-400"
                      }`}
                      style={{ width: `${pred.p * 1.8}%` }}
                    />
                    <span className="absolute right-3 top-1/2 -translate-y-1/2 text-sm font-semibold text-stone-700">
                      {pred.p}%
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      <Caption>
        {words.length === STARTING_WORDS.length ? (
          <>
            That's the entire trick. ChatGPT does this billions of times to
            write an essay — guess one word, add it, guess again. Bigger
            percentages mean the model thinks that word is more likely.
          </>
        ) : (
          <>
            Notice how the guesses changed? Every word you add shifts what's
            likely next. That's why sentences hang together — every guess
            depends on what came before.
          </>
        )}
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 3 — CREATIVITY DIAL (live)
// ════════════════════════════════════════════════════════════════════════════

function Section3Creativity() {
  const [position, setPosition] = useState(1);
  const [promptId, setPromptId] = useState("moon");

  const distribution = useMemo(() => distributionForDial(position), [position]);

  return (
    <SectionCard
      tint="bg-rose-50 border-rose-200"
      number={3}
      eyebrow="how it chooses"
      title="The creativity dial"
      intro="Same model, same question — but how 'adventurous' it's allowed to be. Drag the dial and watch the output change in real time."
    >
      {/* Prompt picker */}
      <div className="space-y-3">
        <label className="block text-sm font-medium text-stone-600">
          Pick a prompt:
        </label>
        <div className="flex flex-wrap gap-2">
          {PROMPTS.map((p) => (
            <button
              key={p.id}
              onClick={() => setPromptId(p.id)}
              className={`px-4 py-2 rounded-full text-sm font-medium transition border-2 ${
                promptId === p.id
                  ? "bg-accent text-white border-accent shadow-sm"
                  : "bg-white text-stone-700 border-stone-200 hover:border-accent-soft"
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {/* Dial */}
      <div className="mt-7">
        <div className="flex justify-between text-sm mb-2">
          <span className="font-semibold text-stone-700">← Boring</span>
          <span className="font-semibold text-stone-700">Wild →</span>
        </div>
        <input
          type="range"
          min={0}
          max={2}
          step={1}
          value={position}
          onChange={(e) => setPosition(parseInt(e.target.value))}
        />
        <div className="flex justify-between mt-2 text-xs">
          {DIAL_LABELS.map((l, i) => (
            <span
              key={l}
              className={`transition ${
                position === i ? "text-accent-deep font-bold text-sm" : "text-stone-400"
              }`}
            >
              {l}
            </span>
          ))}
        </div>
        <div className="mt-3 text-center text-stone-600 text-sm italic">
          {DIAL_DESCRIPTIONS[position]}
        </div>
      </div>

      {/* Live output */}
      <div
        key={`${promptId}-${position}`}
        className="mt-6 p-5 rounded-2xl bg-white border-2 border-rose-200 animate-chunkIn"
      >
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          Output (updates as you drag)
        </div>
        <p className="whitespace-pre-line text-stone-800 text-lg leading-relaxed">
          {CREATIVE_OUTPUTS[promptId][position]}
        </p>
      </div>

      {/* Live mini-viz: probability shape */}
      <div className="mt-5 p-4 rounded-2xl bg-white/70 border border-rose-200">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-3">
          Behind the scenes — how the model would pick the next word for
          "I love eating ___"
        </div>
        <div className="space-y-1.5">
          {distribution.map((d) => (
            <div key={d.word} className="flex items-center gap-2">
              <div className="w-24 text-sm font-mono text-stone-700">{d.word}</div>
              <div className="flex-1 h-5 bg-stone-100 rounded relative overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-rose-300 to-rose-400 bar-fill"
                  style={{ width: `${d.p}%` }}
                />
              </div>
              <div className="w-12 text-xs text-stone-500 font-mono text-right">
                {d.p.toFixed(0)}%
              </div>
            </div>
          ))}
        </div>
        <div className="mt-3 text-xs text-stone-600 italic">
          {position === 0 && "Boring: \"pizza\" wins almost every time."}
          {position === 1 && "Balanced: \"pizza\" usually wins, but the others get a real chance."}
          {position === 2 && "Wild: the bars are nearly even — even \"octopus\" might win."}
        </div>
      </div>

      <Caption>
        The dial doesn't change <em>what</em> the model knows — it changes how
        often it picks the safe word vs. takes a risk. Most chatbots live in
        the middle.
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 4 — TRAINING (live slider)
// ════════════════════════════════════════════════════════════════════════════

function Section4Training() {
  const [training, setTraining] = useState(0); // 0..100
  const [floating, setFloating] = useState(false);
  const floatTimerRef = useRef(null);

  const stage = useMemo(() => stageFor(training), [training]);

  // Log-interpolated "sentences read" counter that ramps continuously.
  const sentencesRead = useMemo(() => {
    if (training === 0) return 0;
    return Math.pow(10, (training / 100) * 9);
  }, [training]);

  const handleSlide = (v) => {
    setTraining(v);
    setFloating(true);
    clearTimeout(floatTimerRef.current);
    floatTimerRef.current = setTimeout(() => setFloating(false), 1400);
  };

  useEffect(() => () => clearTimeout(floatTimerRef.current), []);

  return (
    <SectionCard
      tint="bg-violet-50 border-violet-200"
      number={4}
      eyebrow="how it learned"
      title="It learned by reading the internet"
      intro="Models start out clueless. They get good only by reading text — billions of sentences. Drag the slider to feed it more."
    >
      {/* Big live output */}
      <div className="bg-white rounded-2xl border-2 border-violet-200 p-5">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <span className="text-2xl">🤖</span>
            <span className="text-xs uppercase tracking-wider text-stone-500 font-semibold">
              {stage.label}
            </span>
          </div>
        </div>
        <div
          key={stage.label}
          className="font-mono text-base sm:text-lg text-stone-800 leading-relaxed min-h-[3.5em] animate-chunkIn"
        >
          {stage.output}
        </div>
        <div className="mt-3 text-sm text-stone-600 italic">{stage.note}</div>
      </div>

      {/* Slider with live counter and floating books while dragging */}
      <div className="mt-7 relative">
        <div className="flex justify-between text-sm font-semibold text-stone-700 mb-2">
          <span>📚 nothing</span>
          <span>📚 1 billion sentences</span>
        </div>
        <div className="relative">
          <input
            type="range"
            min={0}
            max={100}
            step={0.5}
            value={training}
            onChange={(e) => handleSlide(parseFloat(e.target.value))}
          />
          {floating && (
            <div className="pointer-events-none absolute inset-x-0 -top-2 h-16 overflow-visible">
              {["📚", "📖", "📰", "📕"].map((b, i) => (
                <span
                  key={`book-${i}`}
                  className="absolute text-xl animate-bookFloat"
                  style={{
                    left: `${15 + i * 22}%`,
                    animationDelay: `${i * 220}ms`,
                  }}
                >
                  {b}
                </span>
              ))}
            </div>
          )}
        </div>
        <div className="mt-4 flex items-center justify-center gap-3 bg-white rounded-2xl border border-violet-200 px-5 py-3 mx-auto max-w-fit shadow-sm">
          <span className="text-xs uppercase tracking-wider text-stone-500">
            Sentences read so far:
          </span>
          <span className="font-mono text-accent-deep font-bold text-xl">
            {fmtSentenceCount(sentencesRead)}
          </span>
        </div>

        {/* Stage tick marks */}
        <div className="mt-4 grid grid-cols-5 gap-1 text-[10px] text-center text-stone-400 font-mono">
          {TRAINING_STAGES.map((s, i) => (
            <div key={s.label} className={training >= s.threshold ? "text-violet-600 font-bold" : ""}>
              {i === 0 ? "0" : i === 1 ? "1K" : i === 2 ? "100K" : i === 3 ? "1M" : "1B"}
            </div>
          ))}
        </div>
      </div>

      <Caption>
        The model itself isn't changing — it's the <em>same</em> blank slate.
        Reading more text just makes its guesses sharper. That's the whole
        difference between a tiny chatbot and ChatGPT.
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// RECAP
// ════════════════════════════════════════════════════════════════════════════

const RECAP_POINTS = [
  { n: 1, text: "LLMs read text in chunks called tokens." },
  { n: 2, text: "They predict one word at a time, based on probabilities." },
  { n: 3, text: "A creativity setting controls how predictable they are." },
  { n: 4, text: "They learn by reading enormous amounts of text." },
];

function Recap() {
  return (
    <section className="rounded-3xl bg-gradient-to-br from-stone-100 to-amber-50 border-2 border-stone-200 p-6 sm:p-10 shadow-sm">
      <div className="text-center mb-6">
        <div className="inline-block bg-accent text-white text-xs font-medium tracking-wider uppercase px-3 py-1 rounded-full mb-3">
          recap
        </div>
        <h2 className="text-2xl sm:text-3xl font-bold text-stone-900">
          What you just learned
        </h2>
      </div>

      <ul className="space-y-3 max-w-xl mx-auto">
        {RECAP_POINTS.map((p) => (
          <li
            key={p.n}
            className="flex items-start gap-4 bg-white/70 rounded-2xl p-4 border border-stone-200"
          >
            <span className="flex-shrink-0 w-8 h-8 rounded-full bg-accent text-white font-bold flex items-center justify-center">
              {p.n}
            </span>
            <span className="text-stone-800 text-base sm:text-lg pt-0.5">
              {p.text}
            </span>
          </li>
        ))}
      </ul>

      <p className="mt-8 text-center text-lg sm:text-xl text-stone-700 italic max-w-xl mx-auto leading-relaxed">
        That's the whole magic. Everything else is just doing this{" "}
        <span className="text-accent-deep font-semibold not-italic">
          really, really fast.
        </span>
      </p>
    </section>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 5 — PROMPT LAB
// ════════════════════════════════════════════════════════════════════════════

function Section5PromptLab() {
  const [questionId, setQuestionId] = useState("sky");
  const [stack, setStack] = useState([]);
  const uidRef = useRef(0);

  const question = LAB_QUESTIONS.find((q) => q.id === questionId);

  const output = useMemo(() => {
    let text = question.base;
    for (const item of stack) {
      const block = ALL_BLOCKS.find((b) => b.id === item.id);
      if (block) text = block.transform(text);
    }
    return text;
  }, [question, stack]);

  const addBlock = (block) => {
    uidRef.current += 1;
    const newUid = uidRef.current;
    setStack((s) => [...s, { id: block.id, uid: newUid }]);
  };
  const removeAt = (idx) => setStack((s) => s.filter((_, i) => i !== idx));
  const move = (idx, dir) =>
    setStack((s) => {
      const j = idx + dir;
      if (j < 0 || j >= s.length) return s;
      const next = [...s];
      [next[idx], next[j]] = [next[j], next[idx]];
      return next;
    });
  const clear = () => setStack([]);

  const stackKey = stack.map((s) => s.uid).join("-");

  return (
    <SectionCard
      tint="bg-sky-50 border-sky-200"
      number={5}
      eyebrow="now you steer it"
      title="Build a prompt — change how it behaves"
      intro="Same model, same question. But you're going to stack instructions in front of it. Each block rewrites the answer in order — and the order matters."
    >
      {/* Question picker */}
      <div>
        <label className="block text-sm font-medium text-stone-600 mb-2">
          Pick what to ask:
        </label>
        <div className="flex flex-wrap gap-2">
          {LAB_QUESTIONS.map((q) => (
            <button
              key={q.id}
              onClick={() => setQuestionId(q.id)}
              className={`px-4 py-2 rounded-full text-sm font-medium transition border-2 ${
                questionId === q.id
                  ? "bg-accent text-white border-accent shadow-sm"
                  : "bg-white text-stone-700 border-stone-200 hover:border-accent-soft"
              }`}
            >
              {q.label}
            </button>
          ))}
        </div>
      </div>

      {/* Your prompt */}
      <div className="mt-7">
        <div className="flex items-center justify-between mb-2">
          <span className="text-sm font-semibold text-stone-700">
            🧱 Your prompt
            {stack.length > 0 && (
              <span className="text-stone-500 font-normal">
                {" "}
                ({stack.length} block{stack.length === 1 ? "" : "s"})
              </span>
            )}
          </span>
          {stack.length > 0 && (
            <button
              onClick={clear}
              className="text-sm text-stone-500 hover:text-stone-800 underline underline-offset-2"
            >
              clear
            </button>
          )}
        </div>
        <div className="bg-white rounded-2xl border-2 border-dashed border-sky-300 p-3 min-h-[5rem]">
          {stack.length === 0 ? (
            <div className="flex items-center justify-center text-stone-400 italic text-sm py-6">
              Empty prompt — pick blocks below to start steering the model.
            </div>
          ) : (
            <ol className="space-y-2">
              {stack.map((item, idx) => {
                const block = ALL_BLOCKS.find((b) => b.id === item.id);
                if (!block) return null;
                return (
                  <li
                    key={item.uid}
                    className="flex items-center gap-2 bg-sky-50 border border-sky-200 rounded-xl p-2 animate-chunkIn"
                  >
                    <span className="font-mono text-xs text-stone-400 w-5 text-center">
                      {idx + 1}
                    </span>
                    <span className="text-xl">{block.emoji}</span>
                    <span className="flex-1 font-medium text-stone-800">
                      {block.label}
                    </span>
                    <span className="text-[10px] uppercase tracking-wider text-stone-400 hidden sm:inline">
                      {block.category}
                    </span>
                    <div className="flex gap-1">
                      <button
                        onClick={() => move(idx, -1)}
                        disabled={idx === 0}
                        className="w-7 h-7 rounded-md text-stone-500 hover:bg-white disabled:opacity-30 disabled:hover:bg-transparent"
                        title="move up"
                      >
                        ↑
                      </button>
                      <button
                        onClick={() => move(idx, 1)}
                        disabled={idx === stack.length - 1}
                        className="w-7 h-7 rounded-md text-stone-500 hover:bg-white disabled:opacity-30 disabled:hover:bg-transparent"
                        title="move down"
                      >
                        ↓
                      </button>
                      <button
                        onClick={() => removeAt(idx)}
                        className="w-7 h-7 rounded-md text-stone-500 hover:bg-rose-100 hover:text-rose-600"
                        title="remove"
                      >
                        ✕
                      </button>
                    </div>
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      </div>

      {/* Palette */}
      <div className="mt-6 space-y-4">
        <div className="text-sm font-semibold text-stone-700">
          🎨 Click any block to add it
        </div>
        {BLOCK_GROUPS.map((g) => (
          <div key={g.name}>
            <div className="text-xs uppercase tracking-wider text-stone-500 font-semibold mb-2">
              <span className="mr-1">{g.emoji}</span>
              {g.name}{" "}
              <span className="text-stone-400 italic normal-case font-normal">
                — {g.note}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {g.blocks.map((b) => (
                <button
                  key={b.id}
                  onClick={() => addBlock(b)}
                  className="px-3 py-1.5 rounded-xl bg-white border-2 border-sky-200 hover:border-accent hover:bg-amber-50 transition text-sm flex items-center gap-1.5 shadow-sm"
                >
                  <span>{b.emoji}</span>
                  <span className="font-medium text-stone-800">{b.label}</span>
                  <span className="text-stone-400 font-mono text-xs">＋</span>
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>

      {/* Output */}
      <div className="mt-7">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          🤖 Model output (updates live)
        </div>
        <div
          key={`${questionId}-${stackKey}`}
          className="bg-white rounded-2xl border-2 border-sky-300 p-5 animate-chunkIn"
        >
          <div className="text-xs text-stone-400 mb-2 font-mono">
            User: "{question.label}"
          </div>
          <p className="text-stone-800 text-base sm:text-lg leading-relaxed whitespace-pre-wrap">
            {output}
          </p>
        </div>
      </div>

      <Caption>
        {stack.length === 0 ? (
          <>
            No blocks yet — that's just the model answering plain. Click
            anything in the palette above to start changing how it talks.
          </>
        ) : stack.length === 1 ? (
          <>
            One block in. Try adding another, or pick a new question and notice
            how the same instruction reshapes a different answer.
          </>
        ) : (
          <>
            Each block runs <em>top to bottom</em> on the answer above it. Try
            moving the same block to the start or end with the ↑↓ buttons —
            you'll often get a different result. That's exactly how real
            prompts work.
          </>
        )}
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 6 — UNDER THE HOOD (real HuggingFace models in the browser)
// ════════════════════════════════════════════════════════════════════════════

const HF_MODELS = [
  {
    id: "Xenova/distilgpt2",
    label: "DistilGPT-2",
    size: "~85 MB",
    note: "Tiny + fast. Loose grammar — good for seeing how a small model rambles.",
    chat: false,
  },
  {
    id: "Xenova/gpt2",
    label: "GPT-2 (small)",
    size: "~125 MB",
    note: "OpenAI's 2019 GPT-2. Bigger than distil; still raw text completion, no chat.",
    chat: false,
  },
  {
    id: "HuggingFaceTB/SmolLM2-135M-Instruct",
    label: "SmolLM2-135M-Instruct",
    size: "~135 MB",
    note: "A real instruct-tuned chat model — answers questions instead of just continuing text.",
    chat: true,
  },
  {
    id: "onnx-community/Qwen2.5-0.5B-Instruct",
    label: "Qwen2.5-0.5B-Instruct",
    size: "~500 MB",
    note: "Best quality here. Slow first download but speaks like a real assistant.",
    chat: true,
  },
];

const PARAM_INFO = {
  temperature:
    "How adventurous it is. Low = picks the safest next word. High = takes wilder risks. (This is the same dial as Section 3.)",
  top_p:
    "Nucleus sampling. Only consider words that together account for this share of the probability. 1.0 = consider all of them, 0.5 = only the most-likely half.",
  top_k:
    "Only ever consider the top-K most likely next words. Lower = more focused, higher = more variety. 0 disables the cap.",
  max_new_tokens:
    "How long the answer is allowed to grow. Each token is roughly a chunk like the ones in Section 1.",
  repetition_penalty:
    "How much to discourage repeating words it already said. 1.0 = no penalty. Bump it up if the model gets stuck in a loop.",
};

// Read architecture stats from a loaded model. Field names vary across model
// families (GPT-2 vs LLaMA-style), so we try both shapes.
function extractModelStats(pipe) {
  const c = pipe?.model?.config || {};
  const pick = (...keys) => keys.find((k) => c[k] != null);
  const get = (...keys) => {
    const k = pick(...keys);
    return k ? c[k] : null;
  };
  return {
    arch:        c.model_type || c.architectures?.[0] || "?",
    hidden:      get("hidden_size", "n_embd", "d_model"),
    layers:      get("num_hidden_layers", "n_layer", "num_layers"),
    heads:       get("num_attention_heads", "n_head"),
    kvHeads:     get("num_key_value_heads"),
    vocab:       get("vocab_size"),
    contextLen:  get("max_position_embeddings", "n_positions", "max_seq_length"),
  };
}

function fmtNum(n) {
  if (n == null) return "?";
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + "M";
  if (n >= 1_000) return (n / 1_000).toFixed(1).replace(/\.0$/, "") + "K";
  return String(n);
}

// ────────────────────────────────────────────────────────────────────────────
// SamplingPipelineProcessor — disables built-in temp/top-k/top-p, applies them
// itself, and captures a snapshot at each stage for the sampling-math viz.
// Caller MUST set temperature=1, top_k=0, top_p=1 on the generate() call so
// the only shaping happening is the one we do here.
// ────────────────────────────────────────────────────────────────────────────

const TOP_PEEK = 8; // how many top tokens to surface for the visualizer

function topByValueDesc(data, start, vocabSize, k, decode) {
  const top = [];
  for (let i = 0; i < vocabSize; i++) {
    const v = data[start + i];
    if (top.length < k) {
      top.push({ id: i, value: v });
      if (top.length === k) top.sort((a, b) => a.value - b.value);
    } else if (v > top[0].value) {
      top[0] = { id: i, value: v };
      top.sort((a, b) => a.value - b.value);
    }
  }
  top.sort((a, b) => b.value - a.value);
  return top.map((t) => ({ id: t.id, token: decode([t.id]), value: t.value }));
}

class SamplingPipelineProcessor extends LogitsProcessor {
  constructor(tokenizer, getParams, onCapture) {
    super();
    this.tokenizer = tokenizer;
    this.getParams = getParams; // returns {temperature, topK, topP, doSample}
    this.onCapture = onCapture;
  }

  _call(input_ids, logits) {
    const data = logits.data;
    const dims = logits.dims;
    const vocabSize = dims[dims.length - 1];
    const start = data.length - vocabSize;
    const decode = (ids) => this.tokenizer.decode(ids);
    const { temperature, topK, topP, doSample } = this.getParams();

    // Snapshot 1 — raw (post-repetition-penalty if enabled, but pre-temp/top-k/top-p)
    const raw = topByValueDesc(data, start, vocabSize, TOP_PEEK, decode);

    // ── apply temperature ──
    if (doSample && temperature !== 1) {
      const T = temperature === 0 ? 1 : temperature; // guard divide-by-zero
      for (let i = 0; i < vocabSize; i++) data[start + i] = data[start + i] / T;
    }
    const afterTemp = topByValueDesc(data, start, vocabSize, TOP_PEEK, decode);

    // ── apply top-K ──
    let topKActive = doSample && topK > 0 && topK < vocabSize;
    if (topKActive) {
      // collect indices of top-K logits, mask the rest to -Infinity
      const all = [];
      for (let i = 0; i < vocabSize; i++) all.push({ id: i, value: data[start + i] });
      all.sort((a, b) => b.value - a.value);
      const keep = new Set();
      for (let i = 0; i < topK; i++) keep.add(all[i].id);
      for (let i = 0; i < vocabSize; i++) {
        if (!keep.has(i)) data[start + i] = -Infinity;
      }
    }
    const afterTopK = topByValueDesc(data, start, vocabSize, TOP_PEEK, decode);

    // ── apply top-P (nucleus) ──
    let topPActive = doSample && topP < 1;
    if (topPActive) {
      let max = -Infinity;
      for (let i = 0; i < vocabSize; i++) {
        if (data[start + i] > max) max = data[start + i];
      }
      const exps = new Float64Array(vocabSize);
      let sum = 0;
      for (let i = 0; i < vocabSize; i++) {
        const v = data[start + i];
        const e = isFinite(v) ? Math.exp(v - max) : 0;
        exps[i] = e;
        sum += e;
      }
      const idx = new Int32Array(vocabSize);
      for (let i = 0; i < vocabSize; i++) idx[i] = i;
      // partial sort by prob desc — use Array sort for simplicity
      const sorted = Array.from(idx).sort((a, b) => exps[b] - exps[a]);
      let cum = 0;
      const keep = new Set();
      for (const i of sorted) {
        const p = exps[i] / sum;
        if (p === 0) break;
        keep.add(i);
        cum += p;
        if (cum >= topP) break;
      }
      for (let i = 0; i < vocabSize; i++) {
        if (!keep.has(i)) data[start + i] = -Infinity;
      }
    }
    const afterTopP = topByValueDesc(data, start, vocabSize, TOP_PEEK, decode);

    // ── softmax → final probabilities the model is about to sample from ──
    let max = -Infinity;
    for (let i = 0; i < vocabSize; i++) {
      if (data[start + i] > max) max = data[start + i];
    }
    let sum = 0;
    for (let i = 0; i < vocabSize; i++) {
      sum += isFinite(data[start + i]) ? Math.exp(data[start + i] - max) : 0;
    }

    // top-N probabilities
    const finalProbs = [];
    for (let i = 0; i < vocabSize; i++) {
      const e = isFinite(data[start + i]) ? Math.exp(data[start + i] - max) : 0;
      const p = e / sum;
      if (p === 0) continue;
      if (finalProbs.length < TOP_PEEK) {
        finalProbs.push({ id: i, prob: p });
        if (finalProbs.length === TOP_PEEK) finalProbs.sort((a, b) => a.prob - b.prob);
      } else if (p > finalProbs[0].prob) {
        finalProbs[0] = { id: i, prob: p };
        finalProbs.sort((a, b) => a.prob - b.prob);
      }
    }
    finalProbs.sort((a, b) => b.prob - a.prob);
    const finalProbsDecoded = finalProbs.map((f) => ({
      id: f.id,
      token: decode([f.id]),
      prob: f.prob,
    }));

    this.onCapture({
      raw,
      afterTemp,
      afterTopK,
      afterTopP,
      finalProbs: finalProbsDecoded,
      params: { temperature, topK, topP, doSample, topKActive, topPActive },
    });

    return logits;
  }
}

// ────────────────────────────────────────────────────────────────────────────
// Glossary + tooltip system — wrap any technical word with <Term k="..."> and
// users get a hover/tap explanation. Plain-English on purpose.
// ────────────────────────────────────────────────────────────────────────────

const GLOSSARY = {
  logits: {
    title: "Logits",
    body: "The raw scores the model gives every token in its vocabulary before any normalization. Higher = the model prefers it more. Can be any real number — positive, negative, huge.",
  },
  softmax: {
    title: "Softmax",
    body: "Turns a list of arbitrary numbers into probabilities: exponentiate each, then divide by the total. Result: every value is between 0 and 1, and they all add up to exactly 1.",
  },
  temperature: {
    title: "Temperature",
    body: "Divides every logit before softmax. Low T (e.g. 0.3) sharpens the distribution — the top choice dominates. High T (e.g. 1.5) flattens it — wilder picks become possible. T = 1 is no-op.",
  },
  topk: {
    title: "Top-K sampling",
    body: "Only consider the K most likely tokens; cut everything else (set to −∞). K = 0 disables it. K = 40 is a common chat default.",
  },
  topp: {
    title: "Top-P (nucleus) sampling",
    body: "Sort tokens by likelihood. Keep adding from the top until their probabilities sum to P. Cut the rest. P = 0.9 keeps the smallest set whose probabilities total ≥ 90%.",
  },
  embeddings: {
    title: "Embeddings",
    body: "A learned lookup table: every token id becomes a vector of numbers (often 512–4096 dims). Tokens with related meanings end up with similar vectors — that's how 'meaning' is encoded.",
  },
  attention: {
    title: "Attention",
    body: "The mechanism that lets each token 'look at' every other token to figure out what's relevant for predicting next. Each layer has multiple attention heads doing this in parallel.",
  },
  transformer: {
    title: "Transformer",
    body: "The architecture all modern LLMs use. A stack of identical blocks (attention + feed-forward network) that progressively refine each token's vector to be context-aware.",
  },
  ffn: {
    title: "Feed-forward network (FFN)",
    body: "The other half of every transformer block. After attention mixes tokens, the FFN processes each one through a small MLP. Most of the model's parameters live here.",
  },
  vocab: {
    title: "Vocabulary size",
    body: "The total number of distinct tokens the model knows. The final layer outputs one score per vocab entry — bigger vocab = more compute per generation step.",
  },
  context: {
    title: "Context length",
    body: "How many tokens fit in the model's working memory at once. Past this it forgets earlier text. ChatGPT models have 128K+; small open models often 1K–8K.",
  },
  hidden: {
    title: "Hidden dimension",
    body: "The width of the vectors moving through the transformer. Each token becomes a vector this long, and every layer transforms vectors of this size.",
  },
  layers: {
    title: "Layers",
    body: "How many transformer blocks the input passes through. Each block can refine the meaning of every token. More layers = more capacity but more compute.",
  },
  heads: {
    title: "Attention heads",
    body: "Inside each layer, attention is split into N heads that look at different relationships in parallel. With 12 heads, the model tracks 12 different patterns at once.",
  },
  arch: {
    title: "Model architecture",
    body: "The 'shape' of the network — e.g. 'gpt2', 'llama', 'qwen2'. Different architectures have small structural tweaks but all are transformers under the hood.",
  },
  greedy: {
    title: "Greedy decoding",
    body: "When temperature = 0, the model just picks the single highest-scoring token every time. Deterministic, but often boring or repetitive.",
  },
  sampling: {
    title: "Sampling",
    body: "Picking the next token at random, weighted by the final probabilities. Without sampling, every run with the same prompt gives the same answer.",
  },
  ninfty: {
    title: "−∞ (negative infinity)",
    body: "After top-K or top-P cuts a token, its logit is set to −∞. Since exp(−∞) = 0, the softmax assigns it zero probability — it can never be picked.",
  },
  repPenalty: {
    title: "Repetition penalty",
    body: "Reduces the score of tokens already in the output, so the model is less likely to repeat itself. 1.0 = off. 1.1–1.3 is a common range.",
  },
  maxTokens: {
    title: "Max new tokens",
    body: "How many tokens the model is allowed to generate before it stops. One token ≈ one chunk like the ones in Section 1 — usually a syllable or short word.",
  },
  token: {
    title: "Token",
    body: "A chunk of text — usually a word, partial word, or punctuation mark. Models read and write in tokens, never in raw characters or whole words.",
  },
  vector: {
    title: "Vector",
    body: "An ordered list of numbers. In neural networks, every concept (a token, an image patch, etc.) gets represented as a vector of hundreds or thousands of numbers.",
  },
  prob: {
    title: "Probability distribution",
    body: "A set of non-negative numbers that add up to 1. After softmax, the model has one of these — each token's number is its chance of being picked.",
  },
};

const TOOLTIP_WIDTH = 280;
const TOOLTIP_MARGIN = 8;

function computeTooltipPos(triggerEl) {
  if (!triggerEl) return null;
  const r = triggerEl.getBoundingClientRect();
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const triggerCenter = r.left + r.width / 2;

  // Horizontal: center on trigger, then clamp to viewport
  let left = triggerCenter - TOOLTIP_WIDTH / 2;
  left = Math.max(TOOLTIP_MARGIN, Math.min(left, vw - TOOLTIP_WIDTH - TOOLTIP_MARGIN));

  // Vertical: prefer above; flip below if not enough space (rough estimate 180px)
  const estHeight = 180;
  const placement = r.top - estHeight - TOOLTIP_MARGIN > 0 ? "top" : "bottom";
  const top =
    placement === "top" ? r.top - TOOLTIP_MARGIN : r.bottom + TOOLTIP_MARGIN;

  // Arrow x-offset within the tooltip (clamped so it doesn't exit the box)
  const arrowX = Math.max(
    12,
    Math.min(TOOLTIP_WIDTH - 12, triggerCenter - left)
  );

  return { left, top, placement, arrowX };
}

function Tooltip({ children, content, title }) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState(null);
  const triggerRef = useRef(null);

  const recompute = () => setPos(computeTooltipPos(triggerRef.current));
  const show = () => {
    setPos(computeTooltipPos(triggerRef.current));
    setOpen(true);
  };
  const hide = () => setOpen(false);

  // Reposition on scroll/resize while open (capture phase to catch nested scrolls)
  useEffect(() => {
    if (!open) return;
    const handler = () => recompute();
    window.addEventListener("scroll", handler, true);
    window.addEventListener("resize", handler);
    return () => {
      window.removeEventListener("scroll", handler, true);
      window.removeEventListener("resize", handler);
    };
  }, [open]);

  // Tap-outside to dismiss (mobile / click-toggle)
  useEffect(() => {
    if (!open) return;
    const onDoc = (e) => {
      if (!triggerRef.current?.contains(e.target)) hide();
    };
    document.addEventListener("click", onDoc);
    return () => document.removeEventListener("click", onDoc);
  }, [open]);

  return (
    <>
      <span
        ref={triggerRef}
        tabIndex={0}
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
        onClick={(e) => {
          e.stopPropagation();
          open ? hide() : show();
        }}
        className="cursor-help underline decoration-dotted decoration-stone-400 underline-offset-[3px] hover:decoration-accent focus:decoration-accent outline-none"
      >
        {children}
      </span>
      {open && pos &&
        createPortal(
          <div
            role="tooltip"
            style={{
              position: "fixed",
              left: pos.left,
              top: pos.top,
              width: TOOLTIP_WIDTH,
              transform:
                pos.placement === "top" ? "translateY(-100%)" : "none",
              zIndex: 9999,
            }}
            className="p-3 rounded-xl bg-stone-900 text-stone-100 shadow-xl text-xs leading-relaxed font-normal not-italic normal-case tracking-normal pointer-events-none"
          >
            {title && (
              <div className="font-bold text-white mb-1 text-sm">{title}</div>
            )}
            <div className="text-stone-200">{content}</div>
            <span
              aria-hidden
              style={{
                position: "absolute",
                left: pos.arrowX - 6,
                ...(pos.placement === "top"
                  ? { top: "100%" }
                  : { bottom: "100%" }),
                width: 0,
                height: 0,
                borderLeft: "6px solid transparent",
                borderRight: "6px solid transparent",
                ...(pos.placement === "top"
                  ? { borderTop: "6px solid #1c1917" }
                  : { borderBottom: "6px solid #1c1917" }),
              }}
            />
          </div>,
          document.body
        )}
    </>
  );
}

function Term({ k, children }) {
  const entry = GLOSSARY[k];
  if (!entry) return <span>{children || k}</span>;
  return (
    <Tooltip title={entry.title} content={entry.body}>
      {children || k}
    </Tooltip>
  );
}

function Section6UnderTheHood() {
  const [modelIdx, setModelIdx] = useState(2); // SmolLM2 default
  const [prompt, setPrompt] = useState("Once upon a time, in a forest at the edge of");
  const [temperature, setTemperature] = useState(0.8);
  const [topP, setTopP] = useState(0.9);
  const [topK, setTopK] = useState(40);
  const [maxNewTokens, setMaxNewTokens] = useState(80);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1.1);

  const [status, setStatus] = useState("idle"); // idle | loading | generating
  const [progress, setProgress] = useState(0); // 0..100 during model load
  const [progressLabel, setProgressLabel] = useState("");
  const [output, setOutput] = useState("");
  const [tokenCount, setTokenCount] = useState(0);
  const [tps, setTps] = useState(0);
  const [error, setError] = useState(null);

  // Under-the-hood visualization state
  const [lastToken, setLastToken] = useState(""); // text the model just emitted
  const [stepCount, setStepCount] = useState(0);  // re-triggers pipeline animation
  const [modelStats, setModelStats] = useState(null); // {hidden, layers, heads, vocab}
  const [history, setHistory] = useState([]); // [{ token, snapshot }]
  const [selectedStep, setSelectedStep] = useState(null); // index into history; null = latest
  const [latestSnapshot, setLatestSnapshot] = useState(null); // most recent capture
  const pendingSnapshotRef = useRef(null);
  // Live params kept in a ref so the processor sees current values without re-instantiation
  const paramsRef = useRef({ temperature: 0.8, topK: 40, topP: 0.9, doSample: true });

  // Cache pipelines per model so the same model isn't re-loaded.
  const pipelinesRef = useRef({});
  const cancelRef = useRef(false);

  const model = HF_MODELS[modelIdx];

  // Keep the param-ref in sync with sliders so the running processor reads fresh values
  useEffect(() => {
    paramsRef.current = {
      temperature,
      topK,
      topP,
      doSample: temperature > 0,
    };
  }, [temperature, topK, topP]);

  // Pull stats once a model is selected & loaded
  useEffect(() => {
    const pipe = pipelinesRef.current[model.id];
    if (pipe) setModelStats(extractModelStats(pipe));
    else setModelStats(null);
    setHistory([]);
    setSelectedStep(null);
    setLatestSnapshot(null);
    setLastToken("");
    setOutput("");
    setStepCount(0);
  }, [model.id]);

  const getPipeline = useCallback(async (id) => {
    if (pipelinesRef.current[id]) return pipelinesRef.current[id];

    setStatus("loading");
    setProgress(0);
    setProgressLabel("starting download…");

    const pipe = await pipeline("text-generation", id, {
      progress_callback: (p) => {
        if (p.status === "progress" && p.file) {
          const pct = Math.round((p.progress ?? 0));
          setProgress(pct);
          setProgressLabel(`downloading ${p.file} — ${pct}%`);
        } else if (p.status === "ready") {
          setProgressLabel("model ready");
        } else if (p.status === "initiate") {
          setProgressLabel(`fetching ${p.file ?? ""}`);
        }
      },
    });

    pipelinesRef.current[id] = pipe;
    setModelStats(extractModelStats(pipe));
    return pipe;
  }, []);

  const handleGenerate = async () => {
    setError(null);
    setOutput("");
    setTokenCount(0);
    setTps(0);
    setLastToken("");
    setStepCount(0);
    setHistory([]);
    setSelectedStep(null);
    setLatestSnapshot(null);
    pendingSnapshotRef.current = null;
    cancelRef.current = false;

    try {
      const pipe = await getPipeline(model.id);
      setStatus("generating");

      const input = model.chat
        ? pipe.tokenizer.apply_chat_template(
            [{ role: "user", content: prompt }],
            { tokenize: false, add_generation_prompt: true }
          )
        : prompt;

      const startedAt = performance.now();
      let count = 0;

      const streamer = new TextStreamer(pipe.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text) => {
          if (cancelRef.current) return;
          setOutput((prev) => prev + text);
          setLastToken(text);
          setStepCount((s) => s + 1);
          count += 1;
          setTokenCount(count);
          const seconds = (performance.now() - startedAt) / 1000;
          if (seconds > 0) setTps(count / seconds);

          // Pair this chosen token with the most recent captured snapshot
          const snap = pendingSnapshotRef.current;
          pendingSnapshotRef.current = null;
          if (snap) {
            setHistory((h) => [...h, { token: text, snapshot: snap }]);
          }
        },
      });

      const captureProcessor = new SamplingPipelineProcessor(
        pipe.tokenizer,
        () => paramsRef.current,
        (snap) => {
          if (cancelRef.current) return;
          pendingSnapshotRef.current = snap;
          setLatestSnapshot(snap);
        }
      );

      await pipe(input, {
        max_new_tokens: maxNewTokens,
        // Built-in temp/top-k/top-p are DISABLED — our processor does the math
        // so we can capture intermediate snapshots. Repetition penalty stays
        // built-in (runs before us; we visualize from there).
        temperature: 1,
        top_p: 1,
        top_k: 0,
        repetition_penalty: repetitionPenalty,
        do_sample: temperature > 0,
        streamer,
        logits_processor: [captureProcessor],
      });
    } catch (err) {
      console.error(err);
      setError(err?.message || String(err));
    } finally {
      setStatus("idle");
    }
  };

  const handleStop = () => {
    cancelRef.current = true;
    setStatus("idle");
  };

  const isBusy = status !== "idle";

  return (
    <SectionCard
      tint="bg-stone-100 border-stone-300"
      number={6}
      eyebrow="the real thing"
      title="Run a real model — right here in your browser"
      intro="Everything above was a friendly simulation. This tab actually downloads a HuggingFace model into your browser and runs it locally. Pick a model, tweak the knobs, hit generate. No server, no API key — your laptop does the math."
    >
      {/* Model picker */}
      <div>
        <label className="block text-sm font-semibold text-stone-700 mb-2">
          🤖 Pick a model
        </label>
        <div className="grid sm:grid-cols-2 gap-2">
          {HF_MODELS.map((m, i) => {
            const selected = i === modelIdx;
            const cached = !!pipelinesRef.current[m.id];
            return (
              <button
                key={m.id}
                onClick={() => !isBusy && setModelIdx(i)}
                disabled={isBusy}
                className={`text-left p-3 rounded-2xl border-2 transition ${
                  selected
                    ? "border-accent bg-amber-50 shadow-sm"
                    : "border-stone-200 bg-white hover:border-accent-soft"
                } ${isBusy ? "opacity-60 cursor-not-allowed" : ""}`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-stone-900">{m.label}</span>
                  <span className="text-xs font-mono text-stone-500">{m.size}</span>
                </div>
                <div className="text-xs text-stone-600 mt-1 leading-snug">
                  {m.note}
                </div>
                <div className="mt-1 flex gap-2 text-[10px] uppercase tracking-wider">
                  <span className={m.chat ? "text-emerald-600" : "text-stone-400"}>
                    {m.chat ? "chat-tuned" : "raw completion"}
                  </span>
                  {cached && <span className="text-violet-600">cached</span>}
                </div>
              </button>
            );
          })}
        </div>
        <p className="text-xs text-stone-500 mt-2 italic">
          First time you pick a model, it downloads (one-time per model). After that it's cached in your browser.
        </p>
      </div>

      {/* Tokenizer comparison — same text, different tokenizers */}
      <div className="mt-7">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          🔤 Tokenizer comparison — different models split your text differently
        </div>
        <TokenizerCompare models={HF_MODELS} />
      </div>

      {/* Prompt */}
      <div className="mt-7">
        <label className="block text-sm font-semibold text-stone-700 mb-2">
          ✍️ Your prompt
        </label>
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={3}
          disabled={isBusy}
          className="w-full bg-white border-2 border-stone-200 focus:border-accent rounded-2xl px-4 py-3 text-base text-stone-900 outline-none transition disabled:opacity-60"
          placeholder={model.chat ? "Ask it a question…" : "Start a sentence to complete…"}
        />
      </div>

      {/* Knobs */}
      <div className="mt-7">
        <div className="text-sm font-semibold text-stone-700 mb-3">
          🎛️ The actual knobs (the ones in real API calls)
        </div>
        <div className="space-y-5 bg-white rounded-2xl border-2 border-stone-200 p-5">
          <Knob
            name="temperature"
            value={temperature}
            min={0}
            max={2}
            step={0.05}
            onChange={setTemperature}
            disabled={isBusy}
            valueFmt={(v) => v.toFixed(2)}
            tip={PARAM_INFO.temperature}
          />
          <Knob
            name="top_p"
            value={topP}
            min={0.05}
            max={1}
            step={0.05}
            onChange={setTopP}
            disabled={isBusy}
            valueFmt={(v) => v.toFixed(2)}
            tip={PARAM_INFO.top_p}
          />
          <Knob
            name="top_k"
            value={topK}
            min={0}
            max={100}
            step={1}
            onChange={setTopK}
            disabled={isBusy}
            valueFmt={(v) => String(v)}
            tip={PARAM_INFO.top_k}
          />
          <Knob
            name="max_new_tokens"
            value={maxNewTokens}
            min={10}
            max={300}
            step={5}
            onChange={setMaxNewTokens}
            disabled={isBusy}
            valueFmt={(v) => String(v)}
            tip={PARAM_INFO.max_new_tokens}
          />
          <Knob
            name="repetition_penalty"
            value={repetitionPenalty}
            min={1}
            max={2}
            step={0.05}
            onChange={setRepetitionPenalty}
            disabled={isBusy}
            valueFmt={(v) => v.toFixed(2)}
            tip={PARAM_INFO.repetition_penalty}
          />
        </div>
      </div>

      {/* Actions */}
      <div className="mt-6 flex flex-wrap gap-3 items-center">
        <button
          onClick={handleGenerate}
          disabled={isBusy || !prompt.trim()}
          className="px-5 py-2.5 rounded-full bg-accent text-white font-semibold shadow-sm hover:bg-accent-deep transition disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {status === "loading" ? "Loading model…" : status === "generating" ? "Generating…" : "▶ Generate"}
        </button>
        {isBusy && (
          <button
            onClick={handleStop}
            className="px-4 py-2 rounded-full bg-white border-2 border-stone-300 text-stone-700 font-medium hover:border-rose-400 hover:text-rose-600 transition"
          >
            stop
          </button>
        )}
        {status === "generating" && (
          <span className="text-xs text-stone-600 font-mono">
            {tokenCount} tokens · {tps.toFixed(1)} tok/s
          </span>
        )}
      </div>

      {/* Loading bar */}
      {status === "loading" && (
        <div className="mt-4 bg-white rounded-2xl border border-stone-200 p-4">
          <div className="flex justify-between text-xs text-stone-600 mb-1">
            <span>{progressLabel}</span>
            <span className="font-mono">{progress}%</span>
          </div>
          <div className="h-2 bg-stone-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-accent-soft to-accent transition-all duration-200"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      {/* Pipeline diagram — animated stages */}
      <div className="mt-7">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          🛠️ The pipeline (every token takes this whole trip)
        </div>
        <ModelStatsStrip stats={modelStats} modelLabel={model.label} />
        <PipelineDiagram
          stepCount={stepCount}
          lastToken={lastToken}
          active={status === "generating"}
          stats={modelStats}
        />
      </div>

      {/* Output */}
      <div className="mt-6">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          🤖 Live output (streaming token-by-token)
        </div>
        <div className="bg-white rounded-2xl border-2 border-stone-300 p-5 min-h-[8rem]">
          {error ? (
            <div className="text-rose-700 text-sm font-mono whitespace-pre-wrap">
              ⚠ {error}
            </div>
          ) : output ? (
            <p className="text-stone-800 text-base leading-relaxed whitespace-pre-wrap">
              <span className="text-stone-400 italic">{prompt}</span>
              <span> </span>
              <span>{output}</span>
              {status === "generating" && (
                <span className="inline-block w-2 h-5 ml-0.5 bg-accent align-middle animate-pulse" />
              )}
            </p>
          ) : (
            <p className="text-stone-400 italic text-sm">
              Press generate — tokens will stream in here exactly the way Section 2 promised.
            </p>
          )}
        </div>
      </div>

      {/* Token history — click any generated token to see its alternatives */}
      <div className="mt-6">
        <div className="flex items-center justify-between mb-2">
          <div className="text-xs uppercase tracking-wider text-stone-500">
            🕰️ Token history (click any token to see what else the model considered)
          </div>
          {history.length > 0 && (
            <button
              onClick={() => setSelectedStep(null)}
              className="text-xs text-stone-500 hover:text-accent-deep underline underline-offset-2"
            >
              jump to latest
            </button>
          )}
        </div>
        <TokenHistoryStrip
          history={history}
          selected={selectedStep}
          onSelect={setSelectedStep}
        />
      </div>

      {/* Probability panel — for the selected (or most-recent) step */}
      <div className="mt-6">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          {selectedStep != null ? (
            <>📊 Top-{TOP_PEEK} candidates at step {selectedStep + 1}</>
          ) : (
            <>
              📊 Top candidates the model is{" "}
              <Term k="sampling">sampling</Term> from (live)
            </>
          )}
        </div>
        <TokenProbPanel
          dist={
            selectedStep != null
              ? history[selectedStep]?.snapshot.finalProbs
              : latestSnapshot?.finalProbs
          }
          chosen={
            selectedStep != null
              ? history[selectedStep]?.token
              : lastToken
          }
        />
      </div>

      {/* Sampling math — five-stage view of the actual transformations */}
      <div className="mt-6">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          🔬 <Term k="sampling">Sampling</Term> math — what the knobs actually do to the{" "}
          <Term k="logits">logits</Term>
        </div>
        <SamplingMathPanel
          snapshot={
            selectedStep != null
              ? history[selectedStep]?.snapshot
              : latestSnapshot
          }
          chosen={
            selectedStep != null
              ? history[selectedStep]?.token
              : lastToken
          }
        />
      </div>

      <Caption>
        Every knob you just touched is a real argument in the HuggingFace / OpenAI API.
        When ChatGPT generates, it's running this exact loop — pick next{" "}
        <Term k="token">token</Term> from a{" "}
        <Term k="prob">probability distribution</Term> shaped by{" "}
        <Term k="temperature">temperature</Term>,{" "}
        <Term k="topp">top_p</Term>, and{" "}
        <Term k="topk">top_k</Term> — just on a much, much bigger model with billions
        more parameters than the one running on your laptop right now.
      </Caption>
    </SectionCard>
  );
}

const KNOB_TERM_KEY = {
  temperature: "temperature",
  top_p: "topp",
  top_k: "topk",
  max_new_tokens: "maxTokens",
  repetition_penalty: "repPenalty",
};

function Knob({ name, value, min, max, step, onChange, disabled, valueFmt, tip }) {
  const termKey = KNOB_TERM_KEY[name];
  return (
    <div>
      <div className="flex items-center justify-between mb-1">
        <label className="font-mono text-sm text-stone-800 font-semibold">
          {termKey ? <Term k={termKey}>{name}</Term> : name}
        </label>
        <span className="font-mono text-sm text-accent-deep font-bold">
          {valueFmt(value)}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
      <div className="text-xs text-stone-600 mt-1 leading-snug italic">{tip}</div>
    </div>
  );
}

// Stage definitions; subtitle is computed per-model so the loaded config shows.
function stagesFor(stats) {
  const s = stats || {};
  return [
    {
      label: "Tokens",
      termKey: "token",
      emoji: "🧱",
      sub: s.vocab ? `vocab = ${fmtNum(s.vocab)}` : "your prompt → ids",
      why: "Your text is split into chunks (Section 1) and mapped to integer IDs from a fixed vocabulary.",
    },
    {
      label: "Embeddings",
      termKey: "embeddings",
      emoji: "🔢",
      sub: s.hidden ? `dim = ${s.hidden}` : "ids → vectors",
      why: "Each id is looked up in a giant table to become a long list of numbers — this is the model's idea of what each token 'means'.",
    },
    {
      label: "Transformer",
      termKey: "transformer",
      emoji: "🧠",
      sub:
        s.layers && s.heads
          ? `layers = ${s.layers}, heads = ${s.heads}`
          : "attention + FFN ×N",
      why: "Stacks of attention + feed-forward layers that mix every token with every other token. This is where the bulk of the model's parameters live.",
    },
    {
      label: "Logits",
      termKey: "logits",
      emoji: "📊",
      sub: s.vocab ? `1 score × ${fmtNum(s.vocab)} tokens` : "score per token",
      why: "The final layer produces one raw score (logit) for every token in the vocabulary — the model's preference for what should come next.",
    },
    {
      label: "Sample",
      termKey: "sampling",
      emoji: "🎲",
      sub: "temp · top-k · top-p · softmax",
      why: "Logits get shaped by your knobs, softmax-ed into probabilities, and one is drawn at random. That sampled token is the model's output.",
    },
  ];
}

function ModelStatsStrip({ stats, modelLabel }) {
  if (!stats) {
    return (
      <div className="mb-3 p-3 rounded-2xl bg-stone-50 border border-stone-200 text-xs text-stone-500 italic">
        Load a model (hit Generate) to read its real config — layer count, hidden
        size, vocab, context length.
      </div>
    );
  }
  const items = [
    { label: "arch",    termKey: "arch",    value: stats.arch },
    { label: "layers",  termKey: "layers",  value: stats.layers },
    { label: "heads",   termKey: "heads",   value: stats.heads },
    { label: "hidden",  termKey: "hidden",  value: stats.hidden },
    { label: "vocab",   termKey: "vocab",   value: stats.vocab ? fmtNum(stats.vocab) : null },
    { label: "context", termKey: "context", value: stats.contextLen ? fmtNum(stats.contextLen) : null },
  ].filter((i) => i.value != null);
  return (
    <div className="mb-3 p-3 rounded-2xl bg-white border-2 border-stone-200">
      <div className="flex items-baseline justify-between mb-2 gap-2">
        <span className="text-xs uppercase tracking-wider text-stone-500 font-semibold">
          {modelLabel} — real architecture (read from <span className="font-mono">model.config</span>)
        </span>
      </div>
      <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
        {items.map((it) => (
          <div
            key={it.label}
            className="rounded-lg border border-stone-200 bg-stone-50 px-2 py-1.5 text-center"
          >
            <div className="text-[10px] uppercase tracking-wider text-stone-500">
              <Term k={it.termKey}>{it.label}</Term>
            </div>
            <div className="font-mono text-sm font-bold text-stone-800 truncate">
              {it.value}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function PipelineDiagram({ stepCount, lastToken, active, stats }) {
  const PIPELINE_STAGES = stagesFor(stats);
  const [hovered, setHovered] = useState(null);
  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-4 sm:p-5">
      <div className="relative">
        <div className="flex items-stretch gap-1 sm:gap-2">
          {PIPELINE_STAGES.map((s, i) => (
            <React.Fragment key={s.label}>
              <button
                type="button"
                onMouseEnter={() => setHovered(i)}
                onMouseLeave={() => setHovered(null)}
                onFocus={() => setHovered(i)}
                onBlur={() => setHovered(null)}
                className={`flex-1 min-w-0 rounded-xl border-2 px-2 py-2 sm:px-3 sm:py-3 text-center transition cursor-help ${
                  active
                    ? "border-accent-soft bg-amber-50"
                    : "border-stone-200 bg-stone-50"
                }`}
              >
                <div className="text-lg sm:text-2xl leading-none">{s.emoji}</div>
                <div className="mt-1 text-[10px] sm:text-xs font-semibold text-stone-800 truncate">
                  {s.label}
                </div>
                <div className="text-[9px] sm:text-[10px] text-stone-500 font-mono leading-tight truncate">
                  {s.sub}
                </div>
              </button>
              {i < PIPELINE_STAGES.length - 1 && (
                <div className="flex items-center text-stone-300 text-lg sm:text-xl px-0.5">
                  →
                </div>
              )}
            </React.Fragment>
          ))}
        </div>

        {/* Traveling pulse — re-keyed per token so the animation re-fires.
            Only rendered while actively generating so it doesn't linger after stop. */}
        {active && stepCount > 0 && (
          <div
            key={stepCount}
            aria-hidden
            className="pointer-events-none absolute top-1/2 w-3 h-3 rounded-full bg-accent shadow-[0_0_12px_4px_rgba(249,115,22,0.5)] animate-pulseFlow"
            style={{ marginLeft: "-6px" }}
          />
        )}
      </div>

      {/* Hover/focus explainer for the stage */}
      <div className="mt-3 text-xs text-stone-600 italic min-h-[1.5em]">
        {hovered != null ? (
          <>
            <span className="font-semibold text-stone-800 not-italic">
              {PIPELINE_STAGES[hovered].label}:
            </span>{" "}
            {PIPELINE_STAGES[hovered].why}
          </>
        ) : (
          <>Hover any stage to see what it does. Pulse fires once per generated token.</>
        )}
      </div>

      {/* Current output token chip */}
      <div className="mt-3 flex items-center gap-2 text-xs">
        <span className="text-stone-500">last token out:</span>
        {lastToken ? (
          <span
            key={`last-${stepCount}`}
            className="font-mono px-2 py-0.5 rounded-md bg-amber-100 text-amber-900 border border-amber-200 animate-tokenPop"
          >
            {lastToken === " " ? "·space·" : JSON.stringify(lastToken)}
          </span>
        ) : (
          <span className="text-stone-400 italic">—</span>
        )}
        <span className="ml-auto text-stone-500 font-mono">step {stepCount}</span>
      </div>
    </div>
  );
}

// Top-10 probability bars for the current step — real numbers from the running model.
function TokenProbPanel({ dist, chosen }) {
  if (!dist || dist.length === 0) {
    return (
      <div className="bg-white rounded-2xl border-2 border-stone-200 p-5 text-sm text-stone-400 italic">
        Generate to see the model's actual top-10 candidate words at each step.
      </div>
    );
  }

  const max = Math.max(...dist.map((d) => d.prob));

  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-4 sm:p-5">
      <div className="space-y-1.5">
        {dist.map((d, i) => {
          const isChosen = chosen && d.token === chosen;
          const pct = (d.prob * 100).toFixed(1);
          const barWidth = `${(d.prob / max) * 100}%`;
          return (
            <div key={`${i}-${d.token}`} className="flex items-center gap-2">
              <div className="w-5 text-[10px] text-stone-400 font-mono text-right">
                {i + 1}
              </div>
              <div
                className={`w-20 sm:w-28 flex-shrink-0 font-mono text-xs truncate ${
                  isChosen ? "text-accent-deep font-bold" : "text-stone-700"
                }`}
                title={d.token}
              >
                {d.token === " " ? "·space·" : JSON.stringify(d.token)}
              </div>
              <div className="flex-1 h-5 bg-stone-100 rounded relative overflow-hidden">
                <div
                  className={`h-full bar-fill ${
                    isChosen
                      ? "bg-gradient-to-r from-accent-soft to-accent"
                      : "bg-gradient-to-r from-stone-300 to-stone-400"
                  }`}
                  style={{ width: barWidth }}
                />
                {isChosen && (
                  <span className="absolute right-1 top-1/2 -translate-y-1/2 text-[10px] font-bold text-white">
                    ← picked
                  </span>
                )}
              </div>
              <div className="w-12 text-xs text-stone-600 font-mono text-right">
                {pct}%
              </div>
            </div>
          );
        })}
      </div>
      <div className="mt-3 text-xs text-stone-500 italic leading-snug">
        These probabilities come straight from the running model after temperature, top-k,
        and top-p shape it. The orange bar is the one that got sampled and added to the output.
      </div>
    </div>
  );
}

// Display the model's actual output as clickable token chips. Selecting one
// drives the prob panel and sampling-math panel back to that step.
function TokenHistoryStrip({ history, selected, onSelect }) {
  if (history.length === 0) {
    return (
      <div className="bg-white rounded-2xl border-2 border-stone-200 p-4 text-sm text-stone-400 italic">
        No tokens yet. Generate to populate the history.
      </div>
    );
  }
  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-3 sm:p-4">
      <div className="flex flex-wrap gap-1">
        {history.map((step, i) => {
          const isSelected = selected === i;
          const display = step.token === " " ? "·" : step.token;
          // top-1 alternative count differing from the chosen one
          return (
            <button
              key={i}
              onClick={() => onSelect(i)}
              className={`group relative px-2 py-1 rounded-md font-mono text-sm border transition ${
                isSelected
                  ? "bg-accent text-white border-accent shadow-sm"
                  : "bg-stone-50 text-stone-800 border-stone-200 hover:border-accent-soft hover:bg-amber-50"
              }`}
              title={`step ${i + 1} — click to inspect`}
            >
              <span className="whitespace-pre">{display}</span>
              <span
                className={`absolute -top-1.5 -right-1.5 text-[8px] font-mono rounded-full px-1 ${
                  isSelected
                    ? "bg-white text-accent-deep"
                    : "bg-stone-200 text-stone-500 group-hover:bg-accent-soft group-hover:text-white"
                }`}
              >
                {i + 1}
              </span>
            </button>
          );
        })}
      </div>
      <div className="mt-3 text-xs text-stone-500 italic">
        {selected != null ? (
          <>
            Inspecting <span className="font-mono">step {selected + 1}</span>. The probability
            panel + sampling math below show what was happening when this token was picked.
          </>
        ) : (
          <>
            Hover/click any chip to rewind. You'll see exactly what the alternatives were and
            how close the runners-up came to being chosen instead.
          </>
        )}
      </div>
    </div>
  );
}

// Five-stage view of the actual sampling math: raw → ÷T → top-K → top-P → softmax → pick.
function SamplingMathPanel({ snapshot, chosen }) {
  if (!snapshot) {
    return (
      <div className="bg-white rounded-2xl border-2 border-stone-200 p-5 text-sm text-stone-400 italic">
        Generate (or click a token in the history above) to see the actual five-step math
        the model just ran.
      </div>
    );
  }

  const { raw, afterTemp, afterTopK, afterTopP, finalProbs, params } = snapshot;
  const tempUsed = params?.temperature ?? 1;
  const topKUsed = params?.topK ?? 0;
  const topPUsed = params?.topP ?? 1;

  // Build a stable union of token IDs across stages so columns line up.
  const ids = [];
  const seen = new Set();
  for (const arr of [raw, afterTemp, afterTopK, afterTopP, finalProbs]) {
    for (const r of arr || []) {
      if (!seen.has(r.id)) {
        seen.add(r.id);
        ids.push({ id: r.id, token: r.token });
      }
    }
  }
  // Cap so the grid doesn't blow up; ranked by raw value.
  const COLUMNS = 6;
  const cols = ids.slice(0, COLUMNS);

  const lookup = (arr, id, key) => {
    const found = arr?.find((x) => x.id === id);
    return found ? found[key] : null;
  };

  const stages = [
    {
      labelNode: (
        <>
          1. Raw <Term k="logits">logits</Term>
        </>
      ),
      caption: "What the model produced (after the embedding + transformer trip)",
      get: (id) => fmtCell(lookup(raw, id, "value")),
      barFor: (id) => barWidthFromLogit(lookup(raw, id, "value"), raw),
      tone: "stone",
    },
    {
      labelNode: (
        <>
          2. ÷ <Term k="temperature">temperature</Term> ({tempUsed.toFixed(2)})
        </>
      ),
      caption:
        params?.doSample === false ? (
          <>
            Skipped — <Term k="greedy">greedy decode</Term> (temperature = 0 → just picks the top one)
          </>
        ) : tempUsed === 1 ? (
          "Skipped — temperature = 1.00 means no scaling"
        ) : tempUsed < 1 ? (
          "Lower T = sharpens. Tall bars get taller; flat bars stay flat."
        ) : (
          "Higher T = flattens. Bars compress toward equal — wilder picks."
        ),
      get: (id) => fmtCell(lookup(afterTemp, id, "value")),
      barFor: (id) => barWidthFromLogit(lookup(afterTemp, id, "value"), afterTemp),
      tone: "amber",
    },
    {
      labelNode: (
        <>
          3. <Term k="topk">Top-K</Term> cut (K = {topKUsed})
        </>
      ),
      caption: !params?.topKActive ? (
        "Skipped — top_k = 0 means 'consider all tokens'"
      ) : (
        <>
          Only the top {topKUsed} survive. Everyone else →{" "}
          <Term k="ninfty">−∞</Term> (probability 0).
        </>
      ),
      get: (id) => {
        const v = lookup(afterTopK, id, "value");
        if (v === null || v === undefined) return "—";
        return isFinite(v) ? fmtCell(v) : "−∞";
      },
      barFor: (id) => barWidthFromLogit(lookup(afterTopK, id, "value"), afterTopK),
      tone: "rose",
    },
    {
      labelNode: (
        <>
          4. <Term k="topp">Top-P</Term> cut (P = {topPUsed.toFixed(2)})
        </>
      ),
      caption: !params?.topPActive
        ? "Skipped — top_p = 1.00 means 'consider all'"
        : `Keep adding tokens (most likely first) until their probability adds up to ${(
            topPUsed * 100
          ).toFixed(0)}%. The rest are cut.`,
      get: (id) => {
        const v = lookup(afterTopP, id, "value");
        if (v === null || v === undefined) return "—";
        return isFinite(v) ? fmtCell(v) : "−∞";
      },
      barFor: (id) => barWidthFromLogit(lookup(afterTopP, id, "value"), afterTopP),
      tone: "violet",
    },
    {
      labelNode: (
        <>
          5. <Term k="softmax">Softmax</Term> → <Term k="prob">probabilities</Term>
        </>
      ),
      caption: "exp() each, divide by total. Now it's a real probability distribution.",
      get: (id) => {
        const p = lookup(finalProbs, id, "prob");
        return p == null ? "—" : `${(p * 100).toFixed(1)}%`;
      },
      barFor: (id) => {
        const p = lookup(finalProbs, id, "prob");
        if (!p) return 0;
        const max = Math.max(...finalProbs.map((f) => f.prob));
        return (p / max) * 100;
      },
      tone: "teal",
    },
  ];

  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-3 sm:p-4 overflow-x-auto">
      <table className="w-full text-xs sm:text-sm border-separate border-spacing-y-1">
        <thead>
          <tr>
            <th className="text-left text-[10px] uppercase tracking-wider text-stone-500 font-semibold pb-1 pr-2 sticky left-0 bg-white z-10">
              stage
            </th>
            {cols.map((c) => {
              const isChosen = chosen && c.token === chosen;
              return (
                <th
                  key={c.id}
                  className={`px-1 py-1 text-center font-mono text-[11px] truncate ${
                    isChosen ? "text-accent-deep font-bold" : "text-stone-700"
                  }`}
                  title={c.token}
                >
                  {c.token === " " ? "·sp·" : JSON.stringify(c.token)}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {stages.map((stage, idx) => (
            <tr key={idx}>
              <td className="align-top py-1.5 pr-2 sticky left-0 bg-white z-10">
                <div className="font-semibold text-stone-800 whitespace-nowrap">
                  {stage.labelNode}
                </div>
                <div className="text-[10px] text-stone-500 italic font-normal max-w-[14rem] leading-tight">
                  {stage.caption}
                </div>
              </td>
              {cols.map((c) => {
                const isChosen = chosen && c.token === chosen;
                const w = stage.barFor(c.id);
                return (
                  <td key={c.id} className="px-1 py-1 align-middle">
                    <div className="relative h-7 bg-stone-50 rounded border border-stone-200 overflow-hidden">
                      <div
                        className={`absolute inset-y-0 left-0 bar-fill ${toneBar(
                          stage.tone,
                          isChosen
                        )}`}
                        style={{ width: `${Math.max(0, Math.min(100, w))}%` }}
                      />
                      <span className="absolute inset-0 flex items-center justify-center font-mono text-[10px] sm:text-[11px] text-stone-700 font-semibold">
                        {stage.get(c.id)}
                      </span>
                    </div>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-3 text-xs text-stone-500 italic leading-snug">
        Same six tokens, watched all the way through. Notice how the orange "picked" column survives every cut and ends up with the largest probability.
      </div>
    </div>
  );
}

// Tokenizer cache — keyed by model id. Tokenizers are tiny (~few MB) so we
// happily download all four on first use of this panel.
const tokenizerCache = {};

function TokenizerCompare({ models }) {
  const [text, setText] = useState("I love eating strawberries.");
  const [tokenizers, setTokenizers] = useState({}); // id → tokenizer
  const [loading, setLoading] = useState({}); // id → bool
  const [errors, setErrors] = useState({}); // id → message

  // Lazy-load each tokenizer in parallel on mount.
  useEffect(() => {
    let cancelled = false;
    models.forEach(async (m) => {
      if (tokenizerCache[m.id] || loading[m.id]) return;
      setLoading((s) => ({ ...s, [m.id]: true }));
      try {
        const tk = await AutoTokenizer.from_pretrained(m.id);
        tokenizerCache[m.id] = tk;
        if (!cancelled) setTokenizers((t) => ({ ...t, [m.id]: tk }));
      } catch (e) {
        console.error(e);
        if (!cancelled)
          setErrors((er) => ({ ...er, [m.id]: e?.message || String(e) }));
      } finally {
        if (!cancelled) setLoading((s) => ({ ...s, [m.id]: false }));
      }
    });
    // Pre-populate from cache for instant render on remount
    setTokenizers((t) => ({ ...t, ...tokenizerCache }));
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-4">
      <input
        type="text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        className="w-full bg-stone-50 border-2 border-stone-200 focus:border-accent rounded-xl px-3 py-2 text-base text-stone-900 outline-none transition mb-3"
        placeholder="Type any sentence…"
      />
      <div className="space-y-2">
        {models.map((m) => {
          const tk = tokenizers[m.id];
          const err = errors[m.id];
          const isLoading = loading[m.id];
          return (
            <div key={m.id} className="border-t border-stone-100 pt-2">
              <div className="flex items-baseline justify-between mb-1.5 gap-2">
                <span className="font-semibold text-stone-800 text-sm">
                  {m.label}
                </span>
                {tk ? (
                  <TokenCountChip text={text} tokenizer={tk} />
                ) : isLoading ? (
                  <span className="text-xs text-stone-400 italic">loading tokenizer…</span>
                ) : err ? (
                  <span className="text-xs text-rose-600 italic truncate max-w-[60%]" title={err}>
                    failed
                  </span>
                ) : null}
              </div>
              {tk && <TokenizedText text={text} tokenizer={tk} />}
            </div>
          );
        })}
      </div>
      <div className="mt-3 text-xs text-stone-500 italic leading-snug">
        Same sentence, different tokenizers. Notice how some models break words
        into more or fewer pieces. The smaller a model's vocabulary, the more chunks it needs.
      </div>
    </div>
  );
}

function TokenCountChip({ text, tokenizer }) {
  const count = useMemo(() => {
    if (!text) return 0;
    try {
      const enc = tokenizer.encode(text, { add_special_tokens: false });
      return enc.length;
    } catch {
      return 0;
    }
  }, [text, tokenizer]);
  return (
    <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-stone-100 text-stone-700 border border-stone-200">
      {count} tokens
    </span>
  );
}

function TokenizedText({ text, tokenizer }) {
  const tokens = useMemo(() => {
    if (!text) return [];
    try {
      const ids = tokenizer.encode(text, { add_special_tokens: false });
      return ids.map((id) => ({ id, text: tokenizer.decode([id]) }));
    } catch {
      return [];
    }
  }, [text, tokenizer]);
  if (tokens.length === 0) {
    return <div className="text-xs text-stone-400 italic">—</div>;
  }
  return (
    <div className="flex flex-wrap gap-1">
      {tokens.map((t, i) => {
        const display = t.text === "" ? "·∅·" : t.text.replace(/^ /, "·") || "·";
        const color = CHUNK_PALETTE[i % CHUNK_PALETTE.length];
        return (
          <span
            key={`${i}-${t.id}`}
            className={`px-2 py-0.5 rounded-md border font-mono text-xs ${color}`}
            title={`id ${t.id}`}
          >
            {display}
          </span>
        );
      })}
    </div>
  );
}

function fmtCell(v) {
  if (v == null) return "—";
  if (!isFinite(v)) return "−∞";
  return v.toFixed(2);
}

function barWidthFromLogit(value, group) {
  if (value == null || !isFinite(value)) return 0;
  const finite = (group || []).map((g) => g.value).filter((v) => isFinite(v));
  if (finite.length === 0) return 0;
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  const span = max - min || 1;
  return ((value - min) / span) * 100;
}

function toneBar(tone, chosen) {
  if (chosen) return "bg-gradient-to-r from-accent-soft to-accent";
  switch (tone) {
    case "amber":  return "bg-gradient-to-r from-amber-200 to-amber-300";
    case "rose":   return "bg-gradient-to-r from-rose-200 to-rose-300";
    case "violet": return "bg-gradient-to-r from-violet-200 to-violet-300";
    case "teal":   return "bg-gradient-to-r from-teal-200 to-teal-300";
    default:       return "bg-gradient-to-r from-stone-200 to-stone-300";
  }
}
