import React, { useState, useMemo, useEffect, useRef } from "react";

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
        {tab === "basics" ? (
          <>
            <Section1Tokens />
            <Section2Predict />
            <Section3Creativity />
            <Section4Training />
            <Recap />
          </>
        ) : (
          <Section5PromptLab />
        )}
      </main>
      <footer className="max-w-3xl mx-auto px-4 sm:px-6 pb-12 text-center text-stone-500 text-sm">
        Made to be playful, not exact. Real models are bigger and weirder.
      </footer>
    </div>
  );
}

function TabNav({ tab, setTab }) {
  const tabs = [
    { id: "basics", label: "Basics",     emoji: "🌱" },
    { id: "lab",    label: "Prompt Lab", emoji: "🧪" },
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
