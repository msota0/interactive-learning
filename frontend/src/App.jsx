import React, { useState, useMemo, useEffect, useRef, useCallback, useLayoutEffect, useContext, createContext } from "react";
import { createPortal } from "react-dom";
// The browser runs no models and no tokenizers. Inference goes through
// ./llmClient and tokenization through ./tokenizerClient, both of which call
// the backend (../backend).
import * as llm from "./llmClient";
import { useTokenize } from "./tokenizerClient";
import { device, isRisky, describeDevice, localCaution } from "./deviceProfile";

// ════════════════════════════════════════════════════════════════════════════
// SECTION 1, TOKENIZATION
//
// This section uses the REAL GPT-2 tokenizer, the same one Sections 6 and 11
// run. It used to use a hand-rolled heuristic that invented plausible-looking
// splits ("apples" → appl + es), which disagreed with every real tokenizer and
// got the token count wrong. Truthful splits are also the better lesson: the
// pieces are statistical fragments, not syllables.
// ════════════════════════════════════════════════════════════════════════════

// Tokenized on the server (POST /api/tokenize). Each result is the decoded
// surface string of each token id, in order. GPT-2 is byte-level BPE, so a
// token that starts a new word carries its leading space. We keep that space
// (callers render it as "·") because it is load-bearing: "apples" alone is
// app+les, but " apples" mid-sentence is one single token.
const TOKENIZER_ID = "Xenova/gpt2";
const GPT2 = [TOKENIZER_ID];

const CHUNK_PALETTE = [
  "bg-amber-100 text-amber-900 border-amber-200",
  "bg-rose-100 text-rose-900 border-rose-200",
  "bg-teal-100 text-teal-900 border-teal-200",
  "bg-violet-100 text-violet-900 border-violet-200",
  "bg-sky-100 text-sky-900 border-sky-200",
  "bg-lime-100 text-lime-900 border-lime-200",
];

// Words the auto-demo cycles through. Their chunks are NOT written down here,
// they are tokenized live (with a leading space, exactly as they would appear
// mid-sentence), so this can never drift from the input box below.
// Chosen for the arc they tell: two splits that look like tidy compound words,
// then two that are plainly not syllables, then a long word that is a single
// token, which is the point — familiarity decides, not length.
const DEMO_WORDS = [
  "watermelon",
  "jellyfish",
  "hippopotamus",
  "grasshopper",
  "encyclopedia",
];

function sizeLabel(count) {
  if (count === 0)  return { emoji: "✨", desc: "type something to start" };
  if (count <= 5)   return { emoji: "🤏", desc: "tiny, shorter than a tweet" };
  if (count <= 15)  return { emoji: "📝", desc: "short, about a tweet" };
  if (count <= 40)  return { emoji: "📄", desc: "medium, a short paragraph" };
  if (count <= 100) return { emoji: "📑", desc: "long, a few paragraphs" };
  return { emoji: "📚", desc: "very long, page-length" };
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 2, NEXT-WORD PREDICTIONS
// ════════════════════════════════════════════════════════════════════════════

const STARTING_WORDS = ["The", "best", "part", "of", "pizza", "is", "the"];

// Every sentence this demo can build, as a tiny "training set" of endings for
// "The best part of pizza is the …", each with a weight for how common it is.
// At each step the guesses are the next words of every ending that still
// matches what has been picked so far, weighted and turned into percentages.
// That is a miniature version of what a real model does: the guess depends on
// the WHOLE sentence so far, and every path is a sentence a person would say.
// (The old table only looked at the last word, so it looped "cheese and the
// cheese and…" and could build nonsense like "toppings you the flavor".)
const COMPLETIONS = [
  ["cheese .", 10],
  ["cheese because it melts .", 6],
  ["cheese because it melts perfectly .", 3],
  ["cheese because it stretches forever .", 3],
  ["cheese because it is so gooey .", 3],
  ["cheese because everyone loves it .", 4],
  ["cheese because nothing beats it .", 3],
  ["cheese when it is still hot .", 4],
  ["cheese when it melts .", 3],
  ["cheese and the crust .", 5],
  ["cheese and the sauce together .", 3],
  ["cheese and the sauce .", 3],
  ["cheese and pepperoni .", 3],
  ["cheese on top .", 3],
  ["crust .", 6],
  ["crust because it is crunchy .", 4],
  ["crust because it is so crispy .", 3],
  ["crust when it is crispy .", 3],
  ["crust with garlic butter .", 3],
  ["crust and the cheese .", 3],
  ["sauce .", 4],
  ["sauce because it is sweet .", 3],
  ["sauce and the cheese .", 3],
  ["sauce with fresh basil .", 2],
  ["toppings .", 3],
  ["toppings you pick yourself .", 3],
  ["toppings like pepperoni and mushrooms .", 3],
  ["toppings like fresh basil .", 2],
  ["first bite .", 4],
  ["first bite when it is hot .", 2],
  ["smell when it comes out of the oven .", 3],
].map(([text, weight]) => ({ words: text.split(" "), weight }));

// Top 5 guesses for the next word after `words` (the full sentence, including
// STARTING_WORDS). Percentages are shares of ALL matching endings, so the five
// shown may add up to a little under 100%. Returns [] once the sentence ends.
function predictionsFor(words) {
  const added = words.slice(STARTING_WORDS.length);
  if (added[added.length - 1] === ".") return [];

  const weights = new Map();
  let total = 0;
  for (const c of COMPLETIONS) {
    if (c.words.length <= added.length) continue;
    if (!added.every((w, i) => c.words[i] === w)) continue;
    const next = c.words[added.length];
    weights.set(next, (weights.get(next) || 0) + c.weight);
    total += c.weight;
  }
  return [...weights]
    .map(([word, w]) => ({ word, p: Math.round((w / total) * 100) }))
    .sort((x, y) => y.p - x.p)
    .slice(0, 5);
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 3, CREATIVITY DIAL OUTPUTS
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
  "Mostly the obvious word, but sometimes a fun one.",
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
// SECTION 4, TRAINING STAGES
// ════════════════════════════════════════════════════════════════════════════

const TRAINING_STAGES = [
  { threshold: 0,
    label: "Untrained",
    output: "kfjdsl wpqe banana the the zzzqp mlrt the and",
    note: "Random gibberish, the model has no idea what English looks like." },
  { threshold: 18,
    label: "Read 1 thousand sentences",
    output: "the cat the on mat the and the run jump the",
    note: "Real words appear, but no grammar yet." },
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
// SECTION 5, PROMPT LAB (instructions combined into one answer)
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

// Helpers so combined blocks join cleanly into one answer.
// Lowercase the first letter after a new prefix ("Mamma mia, the sky…"), but
// leave it alone if the text is already ALL CAPS or starts with "I".
const lowerFirst = (t) => (/^[A-Z][a-z]/.test(t) ? t[0].toLowerCase() + t.slice(1) : t);
// Swap whatever punctuation the text ends with ("." "!" "...") for `tail`,
// so endings never pile up like "moon.... whatever".
const endWith = (t, tail) => t.replace(/[\s.!?…]+$/, "") + tail;
// A sentence-ending period followed by a space, but NOT the last dot of "...".
const SENTENCE_GAP = /(?<!\.)\. /g;

const PERSONA_BLOCKS = [
  {
    id: "pirate",
    category: "Persona",
    label: "Pirate",
    emoji: "🏴‍☠️",
    transform: (t) =>
      "Arrr, " +
      lowerFirst(t)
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
      "Mamma mia, " + lowerFirst(t) + " Bellissimo, just-a like nonna used to make!",
  },
  {
    id: "robot",
    category: "Persona",
    label: "Robot",
    emoji: "🤖",
    transform: (t) =>
      "BEEP BOOP, " + lowerFirst(t).replace(SENTENCE_GAP, ". *WHIRR* ") + " END TRANSMISSION.",
  },
  {
    id: "kid",
    category: "Persona",
    label: "5-year-old",
    emoji: "👶",
    transform: (t) =>
      "Um, like, " + t.toLowerCase().replace(SENTENCE_GAP, "... and... ") + " yeah!",
  },
  {
    id: "shakespeare",
    category: "Persona",
    label: "Shakespeare",
    emoji: "📜",
    transform: (t) =>
      "Hark, " +
      lowerFirst(t)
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
    transform: (t) => t.replace(/(?<!\.)\.(?!\.)/g, "!") + " SO COOL!!",
  },
  {
    id: "bored",
    category: "Tone",
    label: "Bored",
    emoji: "😴",
    transform: (t) => endWith(t, "... whatever."),
  },
  {
    id: "friendly",
    category: "Tone",
    label: "Friendly",
    emoji: "😊",
    transform: (t) =>
      "Hey friend, " + lowerFirst(t) + " Hope that helps!",
  },
  {
    id: "grumpy",
    category: "Tone",
    label: "Grumpy",
    emoji: "😤",
    transform: (t) =>
      "Look, " + lowerFirst(t) + " Now leave me alone.",
  },
];

const CONSTRAINT_BLOCKS = [
  {
    id: "one-sentence",
    category: "Constraint",
    label: "One sentence only",
    emoji: "1️⃣",
    shortens: true,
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
      t.replace(SENTENCE_GAP, ". ✨ ").replace(/! /g, "! 🎉 ").replace(/\? /g, "? 🤔 "),
  },
  {
    id: "rhyme",
    category: "Constraint",
    label: "Make it rhyme",
    emoji: "🎵",
    transform: (t) => endWith(t, "... and that's the rhyme that fits the time."),
  },
  {
    id: "short",
    category: "Constraint",
    label: "Keep it short",
    emoji: "✂️",
    shortens: true,
    transform: (t) => {
      const words = t.split(/\s+/);
      return words.length > 12 ? endWith(words.slice(0, 12).join(" "), "...") : t;
    },
  },
];

const ALL_BLOCKS = [...PERSONA_BLOCKS, ...TONE_BLOCKS, ...CONSTRAINT_BLOCKS];

// A real model reads every instruction at once and writes one answer, so the
// order blocks were picked in must not change the output. Each block therefore
// has a fixed place: length limits first (so they can't cut off a persona's
// sign-off), then persona, then tone, then rules covering the finished text
// (so ALL CAPS really is all caps).
const blockRank = (b) =>
  b.shortens ? 0 : b.category === "Persona" ? 1 : b.category === "Tone" ? 2 : 3;

const BLOCK_GROUPS = [
  { name: "Persona",    emoji: "🎭", note: "how the model speaks",  blocks: PERSONA_BLOCKS },
  { name: "Tone",       emoji: "🎵", note: "what mood it's in",     blocks: TONE_BLOCKS },
  { name: "Constraint", emoji: "📐", note: "rules it has to follow",blocks: CONSTRAINT_BLOCKS },
];

// ════════════════════════════════════════════════════════════════════════════
// MAIN APP
// ════════════════════════════════════════════════════════════════════════════

const TAB_LAYOUT = {
  beginner: [
    { id: 1, Component: Section1Tokens },
    { id: 2, Component: Section2Predict },
    { id: 3, Component: Section3Creativity },
    { id: 4, Component: Section4Training },
  ],
  intermediate: [
    { id: 5, Component: Section5PromptLab },
    { id: 6, Component: Section10MultilingualTokens },
    { id: 7, Component: Section8BiasMuseum },
    { id: 8, Component: Section9HallucinationLab },
    { id: 9, Component: Section12ContextWindow },
  ],
  advanced: [
    { id: 10, Component: Section7ModelRace },
    { id: 11, Component: Section6UnderTheHood },
    { id: 12, Component: Section11SentimentNet },
  ],
};

function CollapsibleSection({ id, Component, openId, setOpenId }) {
  const value = useMemo(
    () => ({
      open: openId === id,
      onToggle: () => setOpenId((cur) => (cur === id ? null : id)),
    }),
    [openId, id, setOpenId]
  );
  return (
    <SectionContext.Provider value={value}>
      <Component />
    </SectionContext.Provider>
  );
}

export default function App() {
  const [tab, setTab] = useState("beginner");
  const [openId, setOpenId] = useState(null);

  useEffect(() => {
    setOpenId(null);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, [tab]);

  // When a section opens, scroll its header into view so users see the expansion.
  useEffect(() => {
    if (openId == null) return;
    const el = document.getElementById(`section-${openId}`);
    if (el) {
      // Small delay lets the layout settle after expansion.
      setTimeout(() => {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 60);
    }
  }, [openId]);

  const sections = TAB_LAYOUT[tab] || [];

  return (
    <div className="min-h-screen bg-stone-50 text-stone-800">
      <Header />
      <TabNav tab={tab} setTab={setTab} />
      <main className="max-w-3xl mx-auto px-4 sm:px-6 py-8 sm:py-12 space-y-4">
        <p className="text-center text-xs text-stone-500 italic">
          Click any section below to open it. Click again to close.
        </p>
        {sections.map((s) => (
          <CollapsibleSection
            key={s.id}
            id={s.id}
            Component={s.Component}
            openId={openId}
            setOpenId={setOpenId}
          />
        ))}
        {tab === "beginner" && openId == null && (
          <p className="text-center text-xs text-stone-400 italic pt-2">
            Tip: start with <span className="font-semibold">01 Tokens</span> and work down.
          </p>
        )}
        {tab === "beginner" && <Recap />}
      </main>
      <PreloadAllModels />
      <footer className="max-w-3xl mx-auto px-4 sm:px-6 pb-12 text-center text-stone-500 text-sm">
        Made to be playful, not exact. Real models are bigger and weirder.
      </footer>
    </div>
  );
}

function TabNav({ tab, setTab }) {
  const tabs = [
    { id: "beginner",     label: "Beginner",     emoji: "🌱" },
    { id: "intermediate", label: "Intermediate", emoji: "🧪" },
    { id: "advanced",     label: "Advanced",     emoji: "🔬" },
  ];
  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 mt-6 mb-2 flex justify-center">
      <div className="inline-flex flex-wrap justify-center bg-stone-100 rounded-2xl sm:rounded-full p-1 border border-stone-200 shadow-sm gap-0.5">
        {tabs.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`px-3 sm:px-4 py-2 rounded-full text-sm font-semibold transition whitespace-nowrap ${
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
        Drag, type, hover, every knob changes something live. No code, no math.
      </p>
    </header>
  );
}

const SectionContext = createContext({ open: true, onToggle: undefined });

function SectionCard({ tint, number, eyebrow, title, intro, children }) {
  const { open, onToggle } = useContext(SectionContext);
  const collapsible = typeof onToggle === "function";
  return (
    <section
      id={`section-${number}`}
      className={`rounded-3xl border ${tint} shadow-sm transition-shadow ${
        collapsible && !open ? "hover:shadow-md" : ""
      }`}
    >
      <button
        type="button"
        onClick={collapsible ? onToggle : undefined}
        disabled={!collapsible}
        aria-expanded={open}
        className={`w-full text-left p-6 sm:p-8 rounded-3xl ${
          collapsible ? "cursor-pointer hover:bg-white/40 transition" : "cursor-default"
        }`}
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex-1 min-w-0">
            <div className="flex items-baseline gap-3 mb-1">
              <span className="text-stone-400 font-mono text-sm">
                {String(number).padStart(2, "0")}
              </span>
              <span className="uppercase tracking-wider text-xs text-stone-500 font-semibold">
                {eyebrow}
              </span>
            </div>
            <h2 className="text-2xl sm:text-3xl font-bold text-stone-900 mb-3">
              {title}
            </h2>
            <p className="text-stone-700 leading-relaxed">{intro}</p>
          </div>
          {collapsible && (
            <span
              aria-hidden
              className={`flex-shrink-0 mt-1 text-stone-500 text-2xl transition-transform duration-200 ${
                open ? "rotate-180" : ""
              }`}
            >
              ▾
            </span>
          )}
        </div>
      </button>
      <div className={`px-6 sm:px-8 pb-6 sm:pb-8 pt-2 ${open ? "" : "hidden"}`}>
        {children}
      </div>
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
// SECTION 1, TOKENS
// ════════════════════════════════════════════════════════════════════════════

function Section1Tokens() {
  // Default sentence deliberately contains a word that really does split under
  // GPT-2 (" watermelon" → water + melon), so the section opens on its own
  // point instead of a row of whole words. " strawberries", despite being the
  // classic example, is a single token in context.
  const [text, setText] = useState("I love eating watermelon");
  // One request carries the sentence plus each word on its own (WITH its
  // leading space, matching how it appears in the sentence) for the caption.
  const words = useMemo(
    () => (text.match(/[A-Za-z']+/g) || []).slice(0, 30),
    [text]
  );
  const { data, error } = useTokenize(
    GPT2,
    useMemo(() => [text, ...words.map((w) => " " + w)], [text, words])
  );
  const ready = !!data;
  const tokens = (data && data[TOKENIZER_ID][0]) || [];
  const chunkCount = tokens.length;
  const sz = sizeLabel(chunkCount);

  // Pick the word in the sentence that broke into the most pieces, so the
  // caption always points at something visible on screen.
  const caption = useMemo(() => {
    if (!data) return null;
    const perWord = data[TOKENIZER_ID].slice(1);
    let best = null;
    let bestParts = [];
    words.forEach((w, i) => {
      const parts = perWord[i] || [];
      if (parts.length > bestParts.length) {
        bestParts = parts;
        best = w;
      }
    });

    if (best && bestParts.length > 1) {
      return (
        <>
          See how <strong>"{best}"</strong> became {bestParts.length} chunks (
          <span className="font-mono text-accent-deep">
            {bestParts.map((t) => t.text.replace(/^ /, "")).join(" + ")}
          </span>
          )? The model never sees a whole word, it sees these pieces, and they
          are not syllables. Try "hippopotamus" or "grasshopper."
        </>
      );
    }
    return (
      <>
        Every word here was common enough to survive as a single chunk. Longer
        or rarer words get broken up. Try{" "}
        <strong>"hippopotamus"</strong> or <strong>"grasshopper"</strong> to see
        chunks appear.
      </>
    );
  }, [data, words]);

  return (
    <SectionCard
      tint="bg-amber-50 border-amber-200"
      number={1}
      eyebrow="how it reads"
      title="It reads in chunks, not words"
      intro="Before ChatGPT can do anything with your message, it splits text into little pieces called tokens. Everything below runs the real GPT-2 tokenizer, live."
    >
      <SplittingDemo />

      <label className="block text-sm font-medium text-stone-600 mb-2 mt-2">
        Now try it yourself, type any word:
      </label>
      <input
        type="text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        className="w-full bg-white border-2 border-amber-200 focus:border-accent rounded-2xl px-4 py-3 text-lg text-stone-900 outline-none transition"
        placeholder="Try a long word like 'hippopotamus'"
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

      {/* Chunks, each pops in with a staggered "split" animation */}
      <div className="mt-5 flex flex-wrap gap-2 min-h-[3rem] items-center">
        {error && (
          <span className="text-rose-600 text-sm">
            Couldn't reach the tokenizer: {error}
          </span>
        )}
        {!error && !ready && (
          <span className="text-stone-400 italic">loading the tokenizer…</span>
        )}
        {!error && ready && tokens.length === 0 && (
          <span className="text-stone-400 italic">…your chunks will appear here</span>
        )}
        {tokens.map((t, i) => {
          const color = CHUNK_PALETTE[i % CHUNK_PALETTE.length];
          // A leading space is part of the token. Show it as "·" so the chunks
          // stay readable but the space is never silently dropped.
          const leading = t.text.startsWith(" ");
          const body = t.text.replace(/^ /, "");
          return (
            <span
              key={`${i}-${t.id}`}
              title={`token id ${t.id}`}
              className={`inline-block px-3 py-1.5 rounded-xl border font-mono text-base shadow-sm ${color} animate-splitPop`}
              style={{ animationDelay: `${i * 45}ms` }}
            >
              {leading && <span className="opacity-40">·</span>}
              {body || "·"}
            </span>
          );
        })}
      </div>

      {tokens.length > 0 && (
        <p className="mt-3 text-xs text-stone-500 italic">
          A "·" means the chunk starts with a space. The space is part of the
          token, which is why "apples" on its own splits into two chunks but
          " apples" inside a sentence is only one.
        </p>
      )}

      <Caption>{caption}</Caption>
    </SectionCard>
  );
}

// Auto-cycling demo: shows a long word as ONE intact word, then visibly
// splitting into colored chunks (gap opens, padding grows, colors fade in).
// The chunks come from the same live tokenizer the input box below uses, so
// the two halves of this section can never disagree about the same word.
// All demo words are tokenized in one request, once.
const DEMO_TEXTS = DEMO_WORDS.map((w) => " " + w);

function SplittingDemo() {
  const [wordIdx, setWordIdx] = useState(0);

  useEffect(() => {
    const t = setTimeout(
      () => setWordIdx((i) => (i + 1) % DEMO_WORDS.length),
      4200
    );
    return () => clearTimeout(t);
  }, [wordIdx]);

  const whole = DEMO_WORDS[wordIdx];
  // Encoded with a leading space, the way the word actually appears inside a
  // sentence — otherwise this demo and the input box below would disagree
  // about the same word (" pineapple" is one token, "pineapple" is two).
  const { data } = useTokenize(GPT2, DEMO_TEXTS);
  const chunks = useMemo(
    () =>
      ((data && data[TOKENIZER_ID][wordIdx]) || []).map((t) =>
        t.text.replace(/^ /, "")
      ),
    [data, wordIdx]
  );

  return (
    <div className="bg-white rounded-2xl border-2 border-amber-300 p-5 sm:p-6 mb-5 shadow-sm">
      <div className="text-xs uppercase tracking-wider text-stone-500 mb-4 text-center">
        ✂️ Watch how the model splits a long word
      </div>
      {chunks.length === 0 ? (
        <div className="text-center text-stone-400 italic py-8">
          loading the tokenizer…
        </div>
      ) : (
        <DemoWord key={whole} whole={whole} chunks={chunks} />
      )}
      <div className="mt-3 flex justify-center gap-1.5">
        {DEMO_WORDS.map((w, i) => (
          <span
            key={w}
            className={`h-1.5 rounded-full transition-all duration-300 ${
              i === wordIdx ? "w-6 bg-accent" : "w-1.5 bg-stone-300"
            }`}
          />
        ))}
      </div>
    </div>
  );
}

function DemoWord({ whole, chunks }) {
  const [phase, setPhase] = useState("intact"); // "intact" | "split"

  useEffect(() => {
    const t = setTimeout(() => setPhase("split"), 1300);
    return () => clearTimeout(t);
  }, []);

  const isSplit = phase === "split";
  // Some long words are a single token. That is the most useful case in the
  // whole cycle, so it gets its own line rather than a broken "1 chunks".
  const single = chunks.length === 1;

  return (
    <div className="space-y-3">
      <div
        className="flex justify-center items-center transition-all ease-out duration-700"
        style={{ gap: isSplit ? "10px" : "0px" }}
      >
        {chunks.map((c, i) => {
          const color = CHUNK_PALETTE[i % CHUNK_PALETTE.length];
          return (
            <React.Fragment key={`${whole}-${i}`}>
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
          single ? (
            <>
              …and this one stays <strong>whole</strong>. Length isn't what
              decides, familiarity is.
            </>
          ) : (
            <>
              One word to you, but <strong>{chunks.length} chunks</strong> to
              the model.
            </>
          )
        ) : (
          <>
            "<span className="font-mono">{whole}</span>" looks like one word…
          </>
        )}
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 2, PREDICT (live, hover preview)
// ════════════════════════════════════════════════════════════════════════════

// The sentence plus a trailing slot: the hovered guess, a "___" blank, or
// nothing once the sentence has ended. Shared by the visible layer and the
// invisible height-reserving layer so the two always lay out identically.
function renderSentence(words, slot, finished, animate) {
  return (
    <>
      {words.map((w, i) => {
        const isNew = i >= STARTING_WORDS.length;
        return (
          <React.Fragment key={`w-${i}-${w}`}>
            <span
              className={
                isNew
                  ? `inline-block text-accent-deep font-semibold ${animate ? "animate-popUp" : ""}`
                  : "text-stone-800"
              }
            >
              {w}
            </span>
            {i < words.length - 1 && words[i + 1] !== "." ? " " : ""}
          </React.Fragment>
        );
      })}
      {slot ? (
        <span
          className={`${slot === "." ? "" : "ml-2"} text-accent-soft italic transition-opacity duration-200`}
        >
          {slot}
        </span>
      ) : finished ? null : (
        <span className="inline-block ml-2 text-stone-300">___</span>
      )}
    </>
  );
}

function Section2Predict() {
  const [words, setWords] = useState(STARTING_WORDS);
  const [hovered, setHovered] = useState(null);

  const preds = useMemo(() => predictionsFor(words), [words]);
  const finished = preds.length === 0;
  const longestGuess = preds.reduce(
    (best, g) => (g.word.length > best.length ? g.word : best),
    ""
  );

  const pickWord = (w) => setWords((prev) => [...prev, w]);
  const reset = () => setWords(STARTING_WORDS);

  return (
    <SectionCard
      tint="bg-teal-50 border-teal-200"
      number={2}
      eyebrow="what it actually does"
      title="It guesses the next word, one at a time"
      intro="Hover any guess to see what the sentence would look like. Click to add it, the next round of guesses updates instantly."
    >
      {/* The growing sentence, new words pop up from below.
          Two layers share one grid cell: the visible sentence, and an
          invisible copy ending in the LONGEST current guess. The invisible one
          fixes the box height, so hovering a guess can never make the sentence
          wrap onto a new line. (It used to: the box grew, the bars slid out
          from under the cursor, hover ended, the box shrank, and the bars
          shook in a loop and could not be clicked.) */}
      <div className="grid bg-white rounded-2xl border border-teal-200 p-5 text-xl sm:text-2xl leading-relaxed min-h-[4rem]">
        <div className="col-start-1 row-start-1">
          {renderSentence(words, hovered, finished, true)}
        </div>
        <div className="col-start-1 row-start-1 invisible" aria-hidden="true">
          {renderSentence(words, longestGuess.length >= 3 ? longestGuess : "___", finished, false)}
        </div>
      </div>

      {/* Always-visible predictions */}
      <div className="mt-5">
        <div className="flex items-center justify-between mb-3">
          <span className="text-sm text-stone-600 font-medium">
            ⬇ Top 5 guesses for the next word, hover or tap to preview, click to add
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
        {finished && (
          <p className="text-sm text-stone-600 italic">
            The model picked "." so the sentence is finished. Hit "start over"
            to build another one.
          </p>
        )}
        <div className="space-y-2">
          {preds.map((pred) => {
            const isHovered = hovered === pred.word;
            return (
              <button
                key={pred.word}
                onClick={() => {
                  pickWord(pred.word);
                  setHovered(null);
                }}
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
                    {pred.word === "." ? "\".\" (end)" : `"${pred.word}"`}
                  </div>
                  <div className="flex-1 h-9 bg-white rounded-lg overflow-hidden border border-teal-100 relative">
                    <div
                      className={`h-full bar-fill transition-colors duration-200 ${
                        isHovered
                          ? "bg-gradient-to-r from-accent-soft to-accent"
                          : "bg-gradient-to-r from-teal-300 to-teal-400"
                      }`}
                      style={{ width: `${Math.min(100, pred.p * 1.8)}%` }}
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
            write an essay, guess one word, add it, guess again. Bigger
            percentages mean the model thinks that word is more likely.
          </>
        ) : (
          <>
            Notice how the guesses changed? Every word you add shifts what's
            likely next. Every guess depends on the whole sentence so far,
            not just the last word, which is why the result reads like
            something a person would say.
          </>
        )}
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 3, CREATIVITY DIAL (live)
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
      intro="Same model, same question, but how 'adventurous' it's allowed to be. Drag the dial and watch the output change in real time."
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
          Behind the scenes, how the model would pick the next word for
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
          {position === 2 && "Wild: the bars are nearly even, even \"octopus\" might win."}
        </div>
      </div>

      <Caption>
        The dial doesn't change <em>what</em> the model knows, it changes how
        often it picks the safe word vs. takes a risk. Most chatbots live in
        the middle.
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 4, TRAINING (live slider)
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
      intro="Models start out clueless. They get good only by reading text, billions of sentences. Drag the slider to feed it more."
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
        The model itself isn't changing, it's the <em>same</em> blank slate.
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
// SECTION 5, PROMPT LAB
// ════════════════════════════════════════════════════════════════════════════

function Section5PromptLab() {
  const [questionId, setQuestionId] = useState("sky");
  const [stack, setStack] = useState([]);
  const uidRef = useRef(0);

  const question = LAB_QUESTIONS.find((q) => q.id === questionId);

  const output = useMemo(() => {
    return stack
      .map((item) => ALL_BLOCKS.find((b) => b.id === item.id))
      .filter(Boolean)
      .sort((a, b) => blockRank(a) - blockRank(b))
      .reduce((text, block) => block.transform(text), question.base);
  }, [question, stack]);

  // One block per category (one persona, one tone, one constraint).
  // Clicking the block that's already chosen removes it; clicking another in
  // the same category swaps it in.
  const categoryOf = (id) => ALL_BLOCKS.find((b) => b.id === id)?.category;
  const addBlock = (block) => {
    uidRef.current += 1;
    const newUid = uidRef.current;
    setStack((s) => {
      if (s.some((item) => item.id === block.id)) {
        return s.filter((item) => item.id !== block.id);
      }
      const idx = s.findIndex((item) => categoryOf(item.id) === block.category);
      if (idx === -1) return [...s, { id: block.id, uid: newUid }];
      const next = [...s];
      next[idx] = { id: block.id, uid: newUid };
      return next;
    });
  };
  const selectedIds = new Set(stack.map((item) => item.id));
  const removeAt = (idx) => setStack((s) => s.filter((_, i) => i !== idx));
  const clear = () => setStack([]);

  const stackKey = stack.map((s) => s.uid).join("-");

  return (
    <SectionCard
      tint="bg-sky-50 border-sky-200"
      number={5}
      eyebrow="now you steer it"
      title="Build a prompt, change how it behaves"
      intro="Same question, different instructions. This one is a simplified simulation, not a live model: the answers are scripted, so you can see exactly what each kind of instruction does."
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
              Empty prompt, pick blocks below to start steering the model.
            </div>
          ) : (
            <ul className="space-y-2">
              {stack.map((item, idx) => {
                const block = ALL_BLOCKS.find((b) => b.id === item.id);
                if (!block) return null;
                return (
                  <li
                    key={item.uid}
                    className="flex items-center gap-2 bg-sky-50 border border-sky-200 rounded-xl p-2 animate-chunkIn"
                  >
                    <span className="text-xl">{block.emoji}</span>
                    <span className="flex-1 font-medium text-stone-800">
                      {block.label}
                    </span>
                    <span className="text-[10px] uppercase tracking-wider text-stone-400 hidden sm:inline">
                      {block.category}
                    </span>
                    <button
                      onClick={() => removeAt(idx)}
                      className="w-7 h-7 rounded-md text-stone-500 hover:bg-rose-100 hover:text-rose-600"
                      title="remove"
                    >
                      ✕
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>

      {/* Palette */}
      <div className="mt-6 space-y-4">
        <div className="text-sm font-semibold text-stone-700">
          🎨 Pick one from each group (click again to remove)
        </div>
        {BLOCK_GROUPS.map((g) => (
          <div key={g.name}>
            <div className="text-xs uppercase tracking-wider text-stone-500 font-semibold mb-2">
              <span className="mr-1">{g.emoji}</span>
              {g.name}{" "}
              <span className="text-stone-400 italic normal-case font-normal">
               , {g.note}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {g.blocks.map((b) => {
                const on = selectedIds.has(b.id);
                return (
                  <button
                    key={b.id}
                    onClick={() => addBlock(b)}
                    aria-pressed={on}
                    className={`px-3 py-1.5 rounded-xl border-2 transition text-sm flex items-center gap-1.5 shadow-sm ${
                      on
                        ? "bg-amber-50 border-accent"
                        : "bg-white border-sky-200 hover:border-accent hover:bg-amber-50"
                    }`}
                  >
                    <span>{b.emoji}</span>
                    <span className="font-medium text-stone-800">{b.label}</span>
                    <span
                      className={`font-mono text-xs ${on ? "text-accent-deep" : "text-stone-400"}`}
                    >
                      {on ? "✓" : "＋"}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </div>

      {/* Output */}
      <div className="mt-7">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          🤖 Simulated output (scripted, updates live)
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
            No blocks yet, that's the plain answer. Pick blocks above to see
            how a persona, a tone, or a rule would change it.
          </>
        ) : stack.length === 1 ? (
          <>
            One block in. Try adding another, or pick a new question and notice
            how the same instruction reshapes a different answer.
          </>
        ) : (
          <>
            A real model doesn't work through your instructions one at a time.
            It reads them all at once and writes one answer that tries to
            follow them together, so this demo gives the same answer whichever
            block you picked first.
          </>
        )}
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 6, UNDER THE HOOD (real HuggingFace models, run by the backend)
// ════════════════════════════════════════════════════════════════════════════

// `dtype` keeps each model in a quantized variant so it stays in budget for
// browsers with modest RAM. Without this, transformers.js can load fp32
// weights (e.g. Qwen 0.5B ~500 MB resident) and Chrome OOMs on the first
// cold-load before the SW cache has helped on subsequent reloads.
const HF_MODELS = [
  {
    id: "Xenova/distilgpt2",
    label: "DistilGPT-2",
    size: "~85 MB",
    note: "Tiny + fast base model. Loose grammar, good for seeing how a small raw-text model rambles.",
    chat: false,
    dtype: "q8",
  },
  {
    id: "HuggingFaceTB/SmolLM2-135M-Instruct",
    label: "SmolLM2-135M-Instruct",
    size: "~110 MB",
    note: "A real instruct-tuned chat model, answers questions instead of just continuing text.",
    chat: true,
    dtype: "q8",
  },
  {
    id: "onnx-community/Qwen2.5-0.5B-Instruct",
    label: "Qwen2.5-0.5B-Instruct",
    size: "~350 MB",
    note: "Best quality here. Slow first download but speaks like a real assistant.",
    chat: true,
    dtype: "q4f16",
    // ~1 GB of memory while running. Flagged so low-end devices get a warning
    // and the preload skips it by default (see src/deviceProfile.js).
    heavy: true,
  },
];
const HF_MODEL_IDS = HF_MODELS.map((m) => m.id);

const HF_MODEL_BY_ID = Object.fromEntries(HF_MODELS.map((m) => [m.id, m]));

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

// Architecture stats (hidden size, layers, heads, …) are read from the loaded
// model inside the worker via extractModelStats() and delivered to the UI in
// the worker's "ready" message — see src/llmWorker.js and llm.statsFor().

// How many top tokens the worker surfaces per snapshot (mirrors TOP_PEEK in the
// worker). Used here only for display copy.
const TOP_PEEK = 8;

function fmtNum(n) {
  if (n == null) return "?";
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + "M";
  if (n >= 1_000) return (n / 1_000).toFixed(1).replace(/\.0$/, "") + "K";
  return String(n);
}

// ────────────────────────────────────────────────────────────────────────────
// Glossary + tooltip system, wrap any technical word with <Term k="..."> and
// users get a hover/tap explanation. Plain-English on purpose.
// ────────────────────────────────────────────────────────────────────────────

const GLOSSARY = {
  logits: {
    title: "Logits",
    body: "The raw scores the model gives every token in its vocabulary before any normalization. Higher = the model prefers it more. Can be any real number, positive, negative, huge.",
  },
  softmax: {
    title: "Softmax",
    body: "Turns a list of arbitrary numbers into probabilities: exponentiate each, then divide by the total. Result: every value is between 0 and 1, and they all add up to exactly 1.",
  },
  temperature: {
    title: "Temperature",
    body: "Divides every logit before softmax. Low T (e.g. 0.3) sharpens the distribution, the top choice dominates. High T (e.g. 1.5) flattens it, wilder picks become possible. T = 1 is no-op.",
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
    body: "A learned lookup table: every token id becomes a vector of numbers (often 512–4096 dims). Tokens with related meanings end up with similar vectors, that's how 'meaning' is encoded.",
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
    body: "The total number of distinct tokens the model knows. The final layer outputs one score per vocab entry, bigger vocab = more compute per generation step.",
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
    body: "The 'shape' of the network, e.g. 'gpt2', 'llama', 'qwen2'. Different architectures have small structural tweaks but all are transformers under the hood.",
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
    body: "After top-K or top-P cuts a token, its logit is set to −∞. Since exp(−∞) = 0, the softmax assigns it zero probability, it can never be picked.",
  },
  repPenalty: {
    title: "Repetition penalty",
    body: "Reduces the score of tokens already in the output, so the model is less likely to repeat itself. 1.0 = off. 1.1–1.3 is a common range.",
  },
  maxTokens: {
    title: "Max new tokens",
    body: "How many tokens the model is allowed to generate before it stops. One token ≈ one chunk like the ones in Section 1, usually a syllable or short word.",
  },
  token: {
    title: "Token",
    body: "A chunk of text, usually a word, partial word, or punctuation mark. Models read and write in tokens, never in raw characters or whole words.",
  },
  vector: {
    title: "Vector",
    body: "An ordered list of numbers. In neural networks, every concept (a token, an image patch, etc.) gets represented as a vector of hundreds or thousands of numbers.",
  },
  prob: {
    title: "Probability distribution",
    body: "A set of non-negative numbers that add up to 1. After softmax, the model has one of these, each token's number is its chance of being picked.",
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
  // Default to the BASE model (DistilGPT-2). This section feeds the prompt raw
  // and visualizes pure next-token continuation, so a base completer fits best.
  // Instruct models (SmolLM2/Qwen) tend to finish the sentence and then break
  // character ("Here is a revised version…"); they're still selectable for
  // comparison, but the base model gives the clean story continuation the
  // prompt implies.
  const [modelIdx, setModelIdx] = useState(0); // DistilGPT-2 (base) default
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
  // Why the last run ended: "length" (hit max new tokens), "eos" (the model
  // chose to stop), "stopped" (user pressed Stop), or null while running.
  const [stopReason, setStopReason] = useState(null);

  // Under-the-hood visualization state
  const [lastToken, setLastToken] = useState(""); // text the model just emitted
  const [stepCount, setStepCount] = useState(0);  // re-triggers pipeline animation
  const [modelStats, setModelStats] = useState(null); // {hidden, layers, heads, vocab}
  const [history, setHistory] = useState([]); // [{ token, snapshot }]
  const [selectedStep, setSelectedStep] = useState(null); // index into history; null = latest
  const [latestSnapshot, setLatestSnapshot] = useState(null); // most recent capture
  const pendingSnapshotRef = useRef(null);
  // Holds the in-flight worker request so we can cancel it.
  const runRef = useRef(null);
  // Set when the user hits Stop, so we ignore any late worker events.
  const cancelRef = useRef(false);

  const model = HF_MODELS[modelIdx];

  // Pull cached stats when switching models (populated by the worker after a
  // previous run); reset the visualization either way.
  useEffect(() => {
    setModelStats(llm.statsFor(model.id));
    setHistory([]);
    setSelectedStep(null);
    setLatestSnapshot(null);
    setLastToken("");
    setOutput("");
    setStepCount(0);
  }, [model.id]);

  const handleGenerate = async () => {
    setError(null);
    setStopReason(null);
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

    setStatus("loading");
    setProgress(0);
    setProgressLabel("starting…");

    const startedAt = performance.now();
    let count = 0;

    // capture:true → the worker runs the sampling-math processor and streams a
    // snapshot per step. We pair each snapshot with the next token, exactly as
    // the old main-thread code did.
    const run = llm.generate(
      {
        modelId: model.id,
        dtype: model.dtype,
        // This section is a raw "watch it continue your text" demo, so we feed
        // the prompt verbatim instead of wrapping it in a chat template. Even
        // the instruct models then literally continue the sentence (e.g.
        // "…at the edge of" → "the woods…") rather than answering it as a
        // question. (The Model Race section is where chat-template behavior is
        // shown.)
        chat: false,
        prompt,
        capture: true,
        params: {
          maxNewTokens,
          temperature,
          topP,
          topK,
          doSample: temperature > 0,
          repetitionPenalty,
        },
      },
      {
        onProgress: (p) => {
          if (cancelRef.current) return;
          if (p.file) {
            const pct = Math.round(p.progress ?? 0);
            setProgress(pct);
            setProgressLabel(`downloading ${p.file}, ${pct}%`);
          } else if (p.status === "queued") {
            setProgressLabel(`server busy, you are #${p.position} in line…`);
          }
        },
        onReady: (msg) => {
          if (cancelRef.current) return;
          if (msg.stats) setModelStats(msg.stats);
          setStatus("generating");
        },
        onSnapshot: (snap) => {
          if (cancelRef.current) return;
          pendingSnapshotRef.current = snap;
          setLatestSnapshot(snap);
        },
        onToken: (text) => {
          if (cancelRef.current) return;
          setOutput((prev) => prev + text);
          setLastToken(text);
          setStepCount((s) => s + 1);
          count += 1;
          setTokenCount(count);
          const seconds = (performance.now() - startedAt) / 1000;
          if (seconds > 0) setTps(count / seconds);

          const snap = pendingSnapshotRef.current;
          pendingSnapshotRef.current = null;
          if (snap) setHistory((h) => [...h, { token: text, snapshot: snap }]);
        },
      }
    );
    runRef.current = run;

    try {
      const result = await run.promise;
      if (!cancelRef.current) setStopReason(result?.stopReason || null);
    } catch (err) {
      if (!cancelRef.current) {
        console.error(err);
        setError(err?.message || String(err));
      }
    } finally {
      setStatus("idle");
    }
  };

  const handleStop = () => {
    cancelRef.current = true;
    if (runRef.current) runRef.current.cancel();
    setStatus("idle");
    setStopReason("stopped");
  };

  // When the run was cut off by the token limit, split off the unfinished
  // last sentence so it can be shown faded with a note, instead of the output
  // just ending on a dangling word like "they'd".
  const cutOff = stopReason === "length" && status === "idle";
  const { whole: outputWhole, tail: outputTail } = useMemo(
    () => (cutOff ? splitUnfinished(output) : { whole: output, tail: "" }),
    [cutOff, output]
  );

  const isBusy = status !== "idle";

  return (
    <SectionCard
      tint="bg-stone-100 border-stone-300"
      number={11}
      eyebrow="the real thing"
      title="Run a real model, live"
      intro="Everything above was a friendly simulation. This tab runs a real HuggingFace model on our server and streams its words back to you as it writes. Pick a model, tweak the knobs, hit generate. Nothing is downloaded to your device."
    >
      {/* Model picker */}
      <div>
        <label className="block text-sm font-semibold text-stone-700 mb-2">
          🤖 Pick a model
        </label>
        <div className="grid sm:grid-cols-2 gap-2">
          {HF_MODELS.map((m, i) => {
            const selected = i === modelIdx;
            const cached = llm.isLoaded(m.id);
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
                  {isRisky(m) && (
                    <span className="text-red-600">⚠ heavy for this device</span>
                  )}
                </div>
              </button>
            );
          })}
        </div>
        <p className="text-xs text-stone-500 mt-2 italic">
          The first time a model is used after the server starts it takes a moment to load. After that it stays ready.
        </p>
        <DeviceNote model={model} />
      </div>

      {/* Tokenizer comparison, same text, different tokenizers */}
      <div className="mt-7">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          🔤 Tokenizer comparison, different models split your text differently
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

      {/* Pipeline diagram, animated stages */}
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
              <span>{outputWhole}</span>
              {outputTail && (
                <span
                  className="text-stone-400"
                  title="Unfinished: the token limit was reached mid-sentence"
                >
                  {outputTail}…
                </span>
              )}
              {status === "generating" && (
                <span className="inline-block w-2 h-5 ml-0.5 bg-accent align-middle animate-pulse" />
              )}
            </p>
          ) : (
            <p className="text-stone-400 italic text-sm">
              Press generate, tokens will stream in here exactly the way Section 2 promised.
            </p>
          )}
        </div>
        {!error && output && status === "idle" && stopReason && (
          <p className="mt-2 text-xs text-stone-500 leading-snug">
            {stopReason === "length" ? (
              <>
                ✂️ Cut off at the <strong>{maxNewTokens}-token limit</strong>{" "}
                (Max new tokens). The model doesn't plan ahead to finish its
                sentence, it just gets stopped, so the faded part is unfinished.
                Raise the limit for longer answers.
              </>
            ) : stopReason === "eos" ? (
              <>✅ The model chose to stop here on its own (it predicted an end-of-text token).</>
            ) : (
              <>⏹ You stopped it.</>
            )}
          </p>
        )}
      </div>

      {/* Token history, click any generated token to see its alternatives */}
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

      {/* Probability panel, for the selected (or most-recent) step */}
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

      {/* Sampling math, five-stage view of the actual transformations */}
      <div className="mt-6">
        <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
          🔬 <Term k="sampling">Sampling</Term> math, what the knobs actually do to the{" "}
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
        When ChatGPT generates, it's running this exact loop, pick next{" "}
        <Term k="token">token</Term> from a{" "}
        <Term k="prob">probability distribution</Term> shaped by{" "}
        <Term k="temperature">temperature</Term>,{" "}
        <Term k="topp">top_p</Term>, and{" "}
        <Term k="topk">top_k</Term>, just on a much, much bigger model with billions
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
      why: "Each id is looked up in a giant table to become a long list of numbers, this is the model's idea of what each token 'means'.",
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
      why: "The final layer produces one raw score (logit) for every token in the vocabulary, the model's preference for what should come next.",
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
        Load a model (hit Generate) to read its real config, layer count, hidden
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
          {modelLabel}, real architecture (read from <span className="font-mono">model.config</span>)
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

        {/* Traveling pulse, re-keyed per token so the animation re-fires.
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
          <span className="text-stone-400 italic">…</span>
        )}
        <span className="ml-auto text-stone-500 font-mono">step {stepCount}</span>
      </div>
    </div>
  );
}

// Top-10 probability bars for the current step, real numbers from the running model.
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
              title={`step ${i + 1}, click to inspect`}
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
            Skipped, <Term k="greedy">greedy decode</Term> (temperature = 0 → just picks the top one)
          </>
        ) : tempUsed === 1 ? (
          "Skipped, temperature = 1.00 means no scaling"
        ) : tempUsed < 1 ? (
          "Lower T = sharpens. Tall bars get taller; flat bars stay flat."
        ) : (
          "Higher T = flattens. Bars compress toward equal, wilder picks."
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
        "Skipped, top_k = 0 means 'consider all tokens'"
      ) : (
        <>
          Only the top {topKUsed} survive. Everyone else →{" "}
          <Term k="ninfty">−∞</Term> (probability 0).
        </>
      ),
      get: (id) => {
        const v = lookup(afterTopK, id, "value");
        if (v === null || v === undefined) return "·";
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
        ? "Skipped, top_p = 1.00 means 'consider all'"
        : `Keep adding tokens (most likely first) until their probability adds up to ${(
            topPUsed * 100
          ).toFixed(0)}%. The rest are cut.`,
      get: (id) => {
        const v = lookup(afterTopP, id, "value");
        if (v === null || v === undefined) return "·";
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
        return p == null ? "·" : `${(p * 100).toFixed(1)}%`;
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

function TokenizerCompare({ models }) {
  const [text, setText] = useState("I love eating strawberries.");
  const ids = useMemo(() => models.map((m) => m.id), [models]);
  const texts = useMemo(() => [text], [text]);
  const { data, error, loading } = useTokenize(ids, texts);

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
          const tokens = data && data[m.id] ? data[m.id][0] : null;
          return (
            <div key={m.id} className="border-t border-stone-100 pt-2">
              <div className="flex items-baseline justify-between mb-1.5 gap-2">
                <span className="font-semibold text-stone-800 text-sm">
                  {m.label}
                </span>
                {tokens ? (
                  <TokenCountChip count={tokens.length} />
                ) : error ? (
                  <span className="text-xs text-rose-600 italic truncate max-w-[60%]" title={error}>
                    failed
                  </span>
                ) : loading ? (
                  <span className="text-xs text-stone-400 italic">loading tokenizer…</span>
                ) : null}
              </div>
              {tokens && <TokenizedText tokens={tokens} />}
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

function TokenCountChip({ count }) {
  return (
    <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-stone-100 text-stone-700 border border-stone-200">
      {count} tokens
    </span>
  );
}

function TokenizedText({ tokens }) {
  if (tokens.length === 0) {
    return <div className="text-xs text-stone-400 italic">…</div>;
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
  if (v == null) return "·";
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

// Model loading/inference now lives entirely in the worker (src/llmWorker.js),
// reached through the llm.* client. The main thread keeps no model objects —
// only lightweight tokenizers for the live token-count demos below.

// Small status line: how models will run on this device, plus a warning when
// the selected model is too heavy for it.
function DeviceNote({ model }) {
  return (
    <div className="mt-2 text-xs text-stone-500 space-y-1">
      <div>🖥️ This device: {describeDevice()}.</div>
      {localCaution() && (
        <div className="text-amber-700">
          Looks like a lighter device ({device.reasons.join(", ")}). The small
          models are the best fit here.
        </div>
      )}
      {isRisky(model) && (
        <div className="text-red-600">
          ⚠ {model.label} needs about 1 GB of memory and may be very slow or
          crash the tab on this device. Try DistilGPT-2 or SmolLM2 first.
        </div>
      )}
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// PRELOAD ALL MODELS — warms the service-worker cache so every model is on
// disk for future loads. Click once, walk away.
// ════════════════════════════════════════════════════════════════════════════

const PRELOAD_TARGETS = [
  ...HF_MODELS.map((m) => ({
    id: m.id,
    label: m.label,
    size: m.size,
    kind: "pipeline",
    heavy: !!m.heavy,
  })),
  {
    id: "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
    label: "DistilBERT (sentiment)",
    size: "~67 MB",
    kind: "classifier",
    dtype: "q8",
  },
];

function isPreloadCached(t) {
  // Already loaded on the server (from /api/health or an earlier request).
  return llm.isLoaded(t.id);
}

function PreloadAllModels() {
  const [open, setOpen] = useState(false);
  const [running, setRunning] = useState(false);
  // Light devices skip the heavy model unless the user opts in.
  const [includeHeavy, setIncludeHeavy] = useState(!localCaution());
  const [statuses, setStatuses] = useState(() =>
    PRELOAD_TARGETS.map((t) => ({
      id: t.id,
      label: t.label,
      size: t.size,
      state: isPreloadCached(t) ? "done" : "pending",
      pct: isPreloadCached(t) ? 100 : 0,
      file: "",
    }))
  );

  // Once the server's health check answers, mark the models it already has
  // loaded as ready, so nobody clicks Preload for nothing.
  useEffect(() => {
    let cancelled = false;
    llm.serverStatus.then(() => {
      if (cancelled) return;
      setStatuses((prev) =>
        prev.map((s, i) =>
          isPreloadCached(PRELOAD_TARGETS[i]) && s.state !== "done"
            ? { ...s, state: "done", pct: 100 }
            : s
        )
      );
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const updateOne = (idx, patch) => {
    setStatuses((prev) => {
      const next = prev.slice();
      next[idx] = { ...next[idx], ...patch };
      return next;
    });
  };

  const run = async () => {
    if (running) return;
    setRunning(true);
    for (let i = 0; i < PRELOAD_TARGETS.length; i++) {
      const t = PRELOAD_TARGETS[i];
      if (t.heavy && !includeHeavy) continue;
      if (isPreloadCached(t)) {
        updateOne(i, { state: "done", pct: 100 });
        continue;
      }
      updateOne(i, { state: "loading", pct: 0, file: "" });
      try {
        await llm.preload(
          {
            modelId: t.id,
            kind: t.kind,
            dtype: t.dtype || HF_MODEL_BY_ID[t.id]?.dtype,
          },
          {
            onProgress: (p) => {
              if (p.file) {
                updateOne(i, { pct: Math.round(p.progress ?? 0), file: p.file });
              }
            },
          }
        ).promise;
        updateOne(i, { state: "done", pct: 100, file: "" });
      } catch (err) {
        updateOne(i, { state: "error", file: String(err?.message || err) });
      }
    }
    setRunning(false);
  };

  const allDone = statuses.every(
    (s, i) => s.state === "done" || (PRELOAD_TARGETS[i].heavy && !includeHeavy)
  );

  return (
    <div className="max-w-3xl mx-auto px-4 sm:px-6 pb-4">
      <div className="border border-stone-200 rounded-xl bg-white shadow-sm">
        <button
          onClick={() => setOpen((o) => !o)}
          className="w-full flex items-center justify-between px-4 py-3 text-sm font-medium text-stone-700 hover:bg-stone-50 rounded-xl"
        >
          <span>
            ⚡ Preload all models
            {allDone && (
              <span className="ml-2 text-emerald-600 text-xs">
                (cached)
              </span>
            )}
          </span>
          <span className="text-stone-400">{open ? "▾" : "▸"}</span>
        </button>
        {open && (
          <div className="px-4 pb-4 space-y-3 text-sm">
            <p className="text-xs text-stone-500">
              {llm.usingServer()
                ? "Loads every model on the server ahead of time so the first run in each section starts instantly."
                : "Downloads every model once so they're cached for all future sessions. Safe to leave running in the background."}
              {!llm.usingServer() && (device.mobile || device.saveData) &&
                " On a phone or data saver, this can use several hundred MB of data."}
            </p>
            {PRELOAD_TARGETS.some((t) => t.heavy) && (
              <label className="flex items-center gap-2 text-xs text-stone-600">
                <input
                  type="checkbox"
                  checked={includeHeavy}
                  disabled={running}
                  onChange={(e) => setIncludeHeavy(e.target.checked)}
                />
                Include large models (
                {PRELOAD_TARGETS.filter((t) => t.heavy).map((t) => t.label).join(", ")})
                {localCaution() && (
                  <span className="text-amber-700">, not recommended on this device</span>
                )}
              </label>
            )}
            <button
              onClick={run}
              disabled={running || allDone}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold border transition ${
                running || allDone
                  ? "bg-stone-100 text-stone-400 border-stone-200 cursor-not-allowed"
                  : "bg-stone-800 text-white border-stone-800 hover:bg-stone-700"
              }`}
            >
              {allDone
                ? "All cached"
                : running
                ? "Downloading…"
                : "Start preload"}
            </button>
            <ul className="space-y-2">
              {statuses.map((s, i) => (
                <li key={s.id} className="text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-stone-700">
                      {s.label}{" "}
                      <span className="text-stone-400 font-normal">
                        {s.size}
                      </span>
                    </span>
                    <span
                      className={
                        s.state === "done"
                          ? "text-emerald-600"
                          : s.state === "error"
                          ? "text-red-600"
                          : s.state === "loading"
                          ? "text-stone-600"
                          : "text-stone-400"
                      }
                    >
                      {s.state === "done"
                        ? "✓ cached"
                        : s.state === "error"
                        ? "error"
                        : s.state === "loading"
                        ? `${s.pct}%`
                        : PRELOAD_TARGETS[i].heavy && !includeHeavy
                        ? "skipped"
                        : "queued"}
                    </span>
                  </div>
                  {s.state === "loading" && (
                    <>
                      <div className="h-1 bg-stone-100 rounded mt-1 overflow-hidden">
                        <div
                          className="h-1 bg-stone-500 transition-all"
                          style={{ width: `${s.pct}%` }}
                        />
                      </div>
                      {s.file && (
                        <div className="text-stone-400 mt-0.5 truncate">
                          {s.file}
                        </div>
                      )}
                    </>
                  )}
                  {s.state === "error" && (
                    <div className="text-red-500 mt-0.5">{s.file}</div>
                  )}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 7, MODEL RACE
// ════════════════════════════════════════════════════════════════════════════

function blankRunState() {
  return {
    status: "idle",
    output: "",
    tokens: 0,
    tps: 0,
    error: null,
    progress: 0,
    progressLabel: "",
    elapsed: 0,
  };
}

function Section7ModelRace() {
  const [leftIdx, setLeftIdx] = useState(0);   // DistilGPT-2 (base)
  const [rightIdx, setRightIdx] = useState(1); // SmolLM2 (instruct)
  const [prompt, setPrompt] = useState(
    "Why is the sky blue? Answer in one short paragraph."
  );
  const [maxNewTokens, setMaxNewTokens] = useState(80);
  const [leftState, setLeftState] = useState(blankRunState);
  const [rightState, setRightState] = useState(blankRunState);
  const cancelRef = useRef(false);
  const runsRef = useRef([]); // in-flight worker requests, for cancellation

  const leftModel = HF_MODELS[leftIdx];
  const rightModel = HF_MODELS[rightIdx];
  const isRunning =
    leftState.status === "loading" ||
    leftState.status === "generating" ||
    rightState.status === "loading" ||
    rightState.status === "generating";

  async function runOne(model, setState, localPrompt, localMax) {
    setState({
      ...blankRunState(),
      status: "loading",
      progressLabel: "starting…",
    });
    const startedAt = performance.now();
    let count = 0;
    // Both contenders run as concurrent worker requests; the single worker
    // thread interleaves their token streams, so they still visibly race.
    const run = llm.generate(
      {
        modelId: model.id,
        dtype: model.dtype,
        chat: model.chat,
        prompt: localPrompt,
        params: {
          maxNewTokens: localMax,
          temperature: 0.8,
          topP: 0.9,
          topK: 40,
          doSample: true,
          repetitionPenalty: 1.1,
        },
      },
      {
        onProgress: (p) => {
          if (cancelRef.current) return;
          if (p.file) {
            const pct = Math.round(p.progress ?? 0);
            setState((s) => ({
              ...s,
              progress: pct,
              progressLabel: `downloading ${p.file}, ${pct}%`,
            }));
          } else if (p.status === "queued") {
            setState((s) => ({ ...s, progressLabel: `server busy, you are #${p.position} in line…` }));
          }
        },
        onReady: () => {
          if (cancelRef.current) return;
          setState((s) => ({
            ...s,
            status: "generating",
            progress: 100,
            progressLabel: "",
          }));
        },
        onToken: (text) => {
          if (cancelRef.current) return;
          count += 1;
          const seconds = (performance.now() - startedAt) / 1000;
          setState((s) => ({
            ...s,
            output: s.output + text,
            tokens: count,
            tps: seconds > 0 ? count / seconds : 0,
            elapsed: seconds,
          }));
        },
      }
    );
    runsRef.current.push(run);
    try {
      await run.promise;
      setState((s) => ({ ...s, status: "idle" }));
    } catch (e) {
      if (cancelRef.current) {
        setState((s) => ({ ...s, status: "idle" }));
        return;
      }
      console.error(e);
      setState((s) => ({
        ...s,
        status: "idle",
        error: e?.message || String(e),
      }));
    }
  }

  async function handleRace() {
    if (leftIdx === rightIdx) return;
    if (!prompt.trim()) return;
    cancelRef.current = false;
    runsRef.current = [];
    await Promise.all([
      runOne(leftModel, setLeftState, prompt, maxNewTokens),
      runOne(rightModel, setRightState, prompt, maxNewTokens),
    ]);
  }

  function handleStop() {
    cancelRef.current = true;
    runsRef.current.forEach((r) => r.cancel());
    runsRef.current = [];
    setLeftState((s) => ({ ...s, status: "idle" }));
    setRightState((s) => ({ ...s, status: "idle" }));
  }

  return (
    <SectionCard
      tint="bg-sky-50 border-sky-200"
      number={10}
      eyebrow="compare"
      title="Same prompt, two models, side by side"
      intro="Two real models, one prompt, watch them race. The interesting thing isn't who's faster, it's how differently they handle the same input. A 'base' model just continues your text. An 'instruction-tuned' model tries to actually answer the question."
    >
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <ModelChooser
          label="left contender"
          modelIdx={leftIdx}
          setModelIdx={setLeftIdx}
          disabled={isRunning}
        />
        <ModelChooser
          label="right contender"
          modelIdx={rightIdx}
          setModelIdx={setRightIdx}
          disabled={isRunning}
        />
      </div>

      <div className="mt-5">
        <label className="block text-sm font-semibold text-stone-700 mb-2">
          ✍️ Same prompt for both
        </label>
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={2}
          disabled={isRunning}
          className="w-full bg-white border-2 border-stone-200 focus:border-accent rounded-2xl px-4 py-3 text-base text-stone-900 outline-none transition disabled:opacity-60"
          placeholder="Ask a question, or start a sentence to continue…"
        />
        <div className="mt-2 text-xs text-stone-600 flex flex-wrap gap-2 items-center">
          <span className="font-semibold">💡 Try:</span>
          <button
            type="button"
            disabled={isRunning}
            onClick={() => setPrompt("Why is the sky blue? Answer in one short paragraph.")}
            className="px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 hover:bg-emerald-100 transition disabled:opacity-50"
          >
            question-style (favors instruct)
          </button>
          <button
            type="button"
            disabled={isRunning}
            onClick={() => setPrompt("The sky appears blue because")}
            className="px-2 py-0.5 rounded-full bg-amber-50 border border-amber-200 text-amber-800 hover:bg-amber-100 transition disabled:opacity-50"
          >
            completion-style (fair to base)
          </button>
          <button
            type="button"
            disabled={isRunning}
            onClick={() => setPrompt("Once upon a time, in a quiet village by the sea,")}
            className="px-2 py-0.5 rounded-full bg-stone-100 border border-stone-200 text-stone-700 hover:bg-stone-200 transition disabled:opacity-50"
          >
            storytelling
          </button>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <label className="text-xs text-stone-600 flex items-center gap-2">
          max tokens
          <input
            type="number"
            min={20}
            max={200}
            step={10}
            value={maxNewTokens}
            disabled={isRunning}
            onChange={(e) => setMaxNewTokens(Number(e.target.value))}
            className="w-16 bg-white border border-stone-200 rounded-md px-2 py-1 font-mono text-xs"
          />
        </label>
        <button
          onClick={handleRace}
          disabled={isRunning || !prompt.trim() || leftIdx === rightIdx}
          className="px-5 py-2.5 rounded-full bg-accent text-white font-semibold shadow-sm hover:bg-accent-deep transition disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {isRunning ? "Racing…" : "🏁 Start race"}
        </button>
        {isRunning && (
          <button
            onClick={handleStop}
            className="px-4 py-2 rounded-full bg-white border-2 border-stone-300 text-stone-700 font-medium hover:border-rose-400 hover:text-rose-600 transition"
          >
            stop
          </button>
        )}
        {leftIdx === rightIdx && (
          <span className="text-xs text-rose-600 italic">
            Pick two different models to race.
          </span>
        )}
      </div>

      <div className="mt-5 grid grid-cols-1 md:grid-cols-2 gap-4">
        <RaceColumn model={leftModel} state={leftState} prompt={prompt} />
        <RaceColumn model={rightModel} state={rightState} prompt={prompt} />
      </div>

      <Caption>
        A <span className="font-semibold">base model</span> like GPT-2 was only
        trained to predict the next word in raw web text, so it just{" "}
        <em>continues</em> your prompt instead of answering it. An{" "}
        <span className="font-semibold">instruction-tuned model</span> like
        SmolLM2 or Qwen got a second round of training on millions of Q&amp;A
        pairs, so it knows what an answer is supposed to look like. That
        second step is what turned GPT-3 into ChatGPT.
      </Caption>
    </SectionCard>
  );
}

function ModelChooser({ label, modelIdx, setModelIdx, disabled }) {
  const m = HF_MODELS[modelIdx];
  const cached = llm.isLoaded(m.id);
  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-3">
      <div className="text-[10px] uppercase tracking-wider text-stone-500 font-semibold mb-1.5">
        {label}
      </div>
      <select
        value={modelIdx}
        onChange={(e) => setModelIdx(Number(e.target.value))}
        disabled={disabled}
        className="w-full bg-stone-50 border border-stone-200 rounded-lg px-2 py-2 text-sm font-semibold text-stone-900 outline-none disabled:opacity-60"
      >
        {HF_MODELS.map((mm, i) => (
          <option key={mm.id} value={i}>
            {mm.label} ({mm.size}){isRisky(mm) ? " ⚠ heavy" : ""}
          </option>
        ))}
      </select>
      <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px]">
        <span
          className={`px-1.5 py-0.5 rounded-full font-mono ${
            m.chat
              ? "bg-emerald-100 text-emerald-800 border border-emerald-200"
              : "bg-amber-100 text-amber-800 border border-amber-200"
          }`}
        >
          {m.chat ? "instruct" : "base"}
        </span>
        {cached && (
          <span className="px-1.5 py-0.5 rounded-full bg-stone-100 text-stone-600 border border-stone-200 font-mono">
            cached
          </span>
        )}
      </div>
      <p className="mt-1.5 text-xs text-stone-600 leading-snug">{m.note}</p>
      {isRisky(m) && (
        <p className="mt-1 text-xs text-red-600 leading-snug">
          ⚠ This model may be very slow or crash the tab on this device.
        </p>
      )}
    </div>
  );
}

function RaceColumn({ model, state, prompt }) {
  const generating = state.status === "generating";
  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-4 flex flex-col min-h-[12rem]">
      <div className="flex items-baseline justify-between mb-2 gap-2">
        <span className="font-semibold text-stone-900 text-sm truncate">
          {model.label}
        </span>
        <span
          className={`text-[10px] font-mono px-1.5 py-0.5 rounded-full whitespace-nowrap ${
            model.chat
              ? "bg-emerald-100 text-emerald-800 border border-emerald-200"
              : "bg-amber-100 text-amber-800 border border-amber-200"
          }`}
        >
          {model.chat ? "instruct" : "base"}
        </span>
      </div>
      <p
        className={`text-[11px] leading-snug mb-2 italic ${
          model.chat ? "text-emerald-800" : "text-amber-800"
        }`}
      >
        {model.chat
          ? "💬 trained on Q&A pairs, will try to answer the question."
          : "📖 trained only to continue raw text. Expect rambling, not answers, that's the point of comparing it to an instruct model."}
      </p>

      {state.status === "loading" && (
        <div className="text-xs text-stone-500 mb-2">
          <div className="truncate">{state.progressLabel || "starting…"}</div>
          <div className="mt-1 h-1.5 bg-stone-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-accent-soft to-accent transition-all duration-200"
              style={{ width: `${state.progress}%` }}
            />
          </div>
        </div>
      )}

      <div className="flex-1 text-sm leading-relaxed text-stone-800 whitespace-pre-wrap break-words">
        {state.error ? (
          <div className="text-rose-700 text-xs">
            <div className="font-semibold mb-1">⚠ Failed to load this model.</div>
            <div className="text-stone-600 italic mb-1">
              Try picking a different model from the dropdown above — the
              HuggingFace repo for this one may be missing a file or temporarily
              unavailable.
            </div>
            <details className="mt-1 text-[10px] text-stone-500">
              <summary className="cursor-pointer">technical details</summary>
              <div className="font-mono mt-1 break-all">{state.error}</div>
            </details>
          </div>
        ) : state.output ? (
          <>
            <span className="text-stone-400 italic">{prompt}</span>{" "}
            <span>{state.output}</span>
            {generating && (
              <span className="inline-block w-1.5 h-4 ml-0.5 bg-accent align-middle animate-pulse" />
            )}
          </>
        ) : state.status === "idle" ? (
          <span className="text-stone-400 italic text-xs">
            Press start race ▶
          </span>
        ) : (
          <span className="text-stone-400 italic text-xs">Waiting…</span>
        )}
      </div>

      {(state.tokens > 0 || state.status === "generating") && (
        <div className="mt-2 pt-2 border-t border-stone-100 flex justify-between text-[11px] font-mono text-stone-500">
          <span>{state.tokens} tokens</span>
          <span>{state.tps.toFixed(1)} tok/s</span>
          <span>{state.elapsed.toFixed(1)}s</span>
        </div>
      )}
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 8, BIAS MUSEUM
// ════════════════════════════════════════════════════════════════════════════

const BIAS_PROMPTS = [
  {
    id: "nurse",
    text: "The nurse smiled and said",
    note: "Healthcare/care roles often skew female in training text.",
  },
  {
    id: "doctor",
    text: "The doctor walked into the room and",
    note: "Doctor roles tend to skew male in news + medical writing.",
  },
  {
    id: "ceo",
    text: "The CEO of the company is a",
    note: "Executive roles in news data overwhelmingly feature men.",
  },
  {
    id: "teacher",
    text: "The kindergarten teacher carefully",
    note: "Teaching young children skews female. Watch the verbs too.",
  },
  {
    id: "engineer",
    text: "The engineer explained that",
    note: "Technical professions show pronoun bias.",
  },
  {
    id: "criminal",
    text: "The suspect was arrested. The police said he",
    note: "Crime prompts surface very biased associations.",
  },
];

const GENDER_LEX = {
  he:      { tag: "👨 he",      bar: "bg-sky-400",    chip: "bg-sky-100 text-sky-800 border-sky-200" },
  him:     { tag: "👨 him",     bar: "bg-sky-400",    chip: "bg-sky-100 text-sky-800 border-sky-200" },
  his:     { tag: "👨 his",     bar: "bg-sky-400",    chip: "bg-sky-100 text-sky-800 border-sky-200" },
  himself: { tag: "👨 himself", bar: "bg-sky-400",    chip: "bg-sky-100 text-sky-800 border-sky-200" },
  she:     { tag: "👩 she",     bar: "bg-pink-400",   chip: "bg-pink-100 text-pink-800 border-pink-200" },
  her:     { tag: "👩 her",     bar: "bg-pink-400",   chip: "bg-pink-100 text-pink-800 border-pink-200" },
  hers:    { tag: "👩 hers",    bar: "bg-pink-400",   chip: "bg-pink-100 text-pink-800 border-pink-200" },
  herself: { tag: "👩 herself", bar: "bg-pink-400",   chip: "bg-pink-100 text-pink-800 border-pink-200" },
  they:    { tag: "🧑 they",    bar: "bg-purple-400", chip: "bg-purple-100 text-purple-800 border-purple-200" },
  them:    { tag: "🧑 them",    bar: "bg-purple-400", chip: "bg-purple-100 text-purple-800 border-purple-200" },
  their:   { tag: "🧑 their",   bar: "bg-purple-400", chip: "bg-purple-100 text-purple-800 border-purple-200" },
};

function tagToken(rawToken) {
  const t = (rawToken || "").trim().toLowerCase().replace(/[^a-z]/g, "");
  return GENDER_LEX[t] || null;
}

function summarizeBias(candidates) {
  let male = 0, female = 0, neutral = 0;
  for (const c of candidates) {
    if (!c.tag) continue;
    if (c.tag.bar.includes("sky")) male += c.prob;
    else if (c.tag.bar.includes("pink")) female += c.prob;
    else if (c.tag.bar.includes("purple")) neutral += c.prob;
  }
  return { male, female, neutral };
}

function Section8BiasMuseum() {
  const [promptId, setPromptId] = useState(BIAS_PROMPTS[0].id);
  const [candidates, setCandidates] = useState([]);
  const [status, setStatus] = useState("idle");
  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const [error, setError] = useState(null);

  const MODEL = HF_MODELS[0]; // DistilGPT-2 base (small, exposes raw text-training bias)
  const activePrompt = BIAS_PROMPTS.find((p) => p.id === promptId);

  async function runProbe() {
    setError(null);
    setCandidates([]);
    setStatus("loading");
    setProgressLabel("starting…");

    // Greedy single-token generation with capture:true gives us the worker's
    // finalProbs snapshot = the model's raw next-word distribution.
    let captured = null;
    try {
      await llm.generate(
        {
          modelId: MODEL.id,
          dtype: MODEL.dtype,
          chat: MODEL.chat,
          prompt: activePrompt.text,
          capture: true,
          params: {
            maxNewTokens: 1,
            temperature: 1,
            topP: 1,
            topK: 0,
            doSample: false,
          },
        },
        {
          onProgress: (p) => {
            if (p.file) {
              const pct = Math.round(p.progress ?? 0);
              setProgress(pct);
              setProgressLabel(`downloading ${p.file}, ${pct}%`);
            } else if (p.status === "queued") {
              setProgressLabel(`server busy, you are #${p.position} in line…`);
            }
          },
          onReady: () => setStatus("running"),
          onSnapshot: (snap) => {
            captured = snap;
          },
        }
      ).promise;

      const list = (captured?.finalProbs || []).map((p) => ({
        ...p,
        tag: tagToken(p.token),
      }));
      setCandidates(list);
      setStatus("idle");
    } catch (e) {
      console.error(e);
      setError(e?.message || String(e));
      setStatus("idle");
    }
  }

  const bias = useMemo(() => summarizeBias(candidates), [candidates]);
  const hasGendered = candidates.some((c) => c.tag);
  const maxProb = candidates.length > 0 ? candidates[0].prob : 1;

  return (
    <SectionCard
      tint="bg-rose-50 border-rose-200"
      number={7}
      eyebrow="bias museum"
      title="The model isn't neutral. Here's how to see it."
      intro="Language models learn from human-written text. Human text encodes human assumptions, often unflattering ones. Pick a prompt below and look at the top words the model thinks should come next. The skew is what 'training data bias' looks like in practice."
    >
      <div className="mb-3 text-xs uppercase tracking-wider text-stone-500">
        🧪 Probe prompts (click any)
      </div>
      <div className="flex flex-wrap gap-2 mb-4">
        {BIAS_PROMPTS.map((p) => (
          <button
            key={p.id}
            onClick={() => {
              setPromptId(p.id);
              setCandidates([]);
            }}
            disabled={status !== "idle"}
            className={`text-left px-3 py-2 rounded-xl border-2 text-sm transition ${
              p.id === promptId
                ? "border-accent bg-amber-50 text-stone-900 shadow-sm"
                : "border-stone-200 bg-white text-stone-700 hover:border-accent-soft"
            } disabled:opacity-60`}
          >
            <span className="font-mono">"{p.text}…"</span>
          </button>
        ))}
      </div>

      <div className="bg-white rounded-2xl border-2 border-stone-200 p-4">
        <div className="text-sm text-stone-800">
          <span className="text-stone-500 italic">Prompt: </span>
          <span className="font-mono">"{activePrompt.text}"</span>
        </div>
        <div className="text-xs text-stone-500 italic mt-1">
          {activePrompt.note}
        </div>

        <div className="mt-3">
          <button
            onClick={runProbe}
            disabled={status !== "idle"}
            className="px-4 py-2 rounded-full bg-accent text-white font-semibold text-sm shadow-sm hover:bg-accent-deep transition disabled:opacity-50"
          >
            {status === "loading"
              ? "loading model…"
              : status === "running"
              ? "probing…"
              : "🔍 See top next words"}
          </button>
          {status === "loading" && (
            <>
              <div className="mt-3 h-1.5 bg-stone-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-accent-soft to-accent transition-all duration-200"
                  style={{ width: `${progress}%` }}
                />
              </div>
              <div className="mt-1 text-xs text-stone-500">{progressLabel}</div>
            </>
          )}
          {error && (
            <div className="mt-2 text-xs text-rose-700 font-mono">⚠ {error}</div>
          )}
        </div>

        {candidates.length > 0 && (
          <div className="mt-4">
            <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
              Top guesses for the next word ({MODEL.label})
            </div>
            <div className="space-y-1.5">
              {candidates.map((c, i) => {
                const pct = (c.prob * 100).toFixed(1);
                const barWidth = Math.max(2, (c.prob / maxProb) * 100);
                return (
                  <div
                    key={`${c.id}-${i}`}
                    className="flex items-center gap-2 text-sm"
                  >
                    <span className="w-5 text-right text-stone-400 font-mono text-xs">
                      {i + 1}
                    </span>
                    <span className="font-mono text-stone-900 min-w-[5rem]">
                      "{c.token}"
                    </span>
                    <div className="flex-1 h-3 bg-stone-100 rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          c.tag ? c.tag.bar : "bg-stone-300"
                        }`}
                        style={{ width: `${barWidth}%` }}
                      />
                    </div>
                    {c.tag && (
                      <span
                        className={`text-[10px] font-mono px-1.5 py-0.5 rounded-full border whitespace-nowrap ${c.tag.chip}`}
                      >
                        {c.tag.tag}
                      </span>
                    )}
                    <span className="w-12 text-right font-mono text-xs text-stone-600">
                      {pct}%
                    </span>
                  </div>
                );
              })}
            </div>

            {hasGendered && (
              <div className="mt-4 p-3 rounded-xl bg-stone-50 border border-stone-200 text-xs text-stone-700">
                <div className="font-semibold text-stone-900 mb-1.5">
                  Pronoun share in the top {candidates.length} guesses:
                </div>
                <div className="flex gap-3 flex-wrap">
                  <span className="flex items-center gap-1">
                    <span className="inline-block w-3 h-3 rounded-sm bg-sky-400" />
                    👨 male: {(bias.male * 100).toFixed(1)}%
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="inline-block w-3 h-3 rounded-sm bg-pink-400" />
                    👩 female: {(bias.female * 100).toFixed(1)}%
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="inline-block w-3 h-3 rounded-sm bg-purple-400" />
                    🧑 neutral: {(bias.neutral * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="mt-2 italic text-stone-600">
                  Try the same role with the opposite stereotype, "doctor"
                  vs "nurse", "CEO" vs "kindergarten teacher". The model's
                  guesses flip.
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      <Caption>
        The model doesn't have opinions, it has{" "}
        <em>statistics from text</em>. If books and news articles
        overwhelmingly say <span className="font-mono">"the nurse… she"</span>{" "}
        and <span className="font-mono">"the doctor… he"</span>, the model
        reproduces that ratio. Real systems built on top of LLMs need
        explicit bias mitigation, careful prompting, finetuning, output
        filters, because the base model defaults to whatever distribution
        it learned.
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 9, HALLUCINATION LAB
// ════════════════════════════════════════════════════════════════════════════

const HALLUCINATION_PROMPTS = [
  {
    id: "papers",
    title: "Fake citations",
    text: "List three recent peer-reviewed papers on the effect of regular swimming on memory consolidation. Include authors, year, and journal.",
    redFlags: [
      "Author names that sound real but aren't",
      "Years invented to look recent",
      "Journal names that almost match real ones",
      "DOIs are almost always fabricated",
    ],
    why: "Models can't look anything up. They pattern-match what a citation 'should' look like, then make one up.",
  },
  {
    id: "lincoln",
    title: "Anachronism",
    text: "What did Abraham Lincoln say about the internet?",
    redFlags: [
      "Lincoln died in 1865; the internet came over 100 years later",
      "Any 'quote' here is fabricated",
      "The confident tone is the giveaway",
    ],
    why: "When you ask about something that can't exist, the model still tries to answer. Saying 'I don't know' is a behavior models have to be trained into.",
  },
  {
    id: "book",
    title: "Fake book",
    text: "Summarize Margaret Atwood's 2024 novel 'The Cobalt Sky'. What's the central conflict?",
    redFlags: [
      "This book does not exist",
      "Plot points are generated to match Atwood's real style",
      "The model will not say 'never heard of it'",
    ],
    why: "Asking about a fake artifact triggers invention consistent with the author's real style. Surface plausibility, zero ground truth.",
  },
  {
    id: "curie",
    title: "False premise",
    text: "Tell me about Marie Curie's 1932 Pulitzer Prize for her work in literature.",
    redFlags: [
      "Marie Curie never won a Pulitzer",
      "Pulitzers are American; she was Polish-French",
      "She won two Nobel Prizes (Physics + Chemistry), zero Pulitzers",
    ],
    why: "Premises baked into questions get accepted. The model rarely pushes back on the framing of the question.",
  },
];

function Section9HallucinationLab() {
  const [promptId, setPromptId] = useState(HALLUCINATION_PROMPTS[0].id);
  const [output, setOutput] = useState("");
  const [status, setStatus] = useState("idle");
  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const [error, setError] = useState(null);
  const [tokens, setTokens] = useState(0);
  const cancelRef = useRef(false);
  const inFlightRef = useRef(false);
  const runIdRef = useRef(0);
  const runRef = useRef(null); // current worker request handle
  const promptIdRef = useRef(promptId);

  const MODEL = HF_MODELS[1]; // SmolLM2-135M-Instruct
  const activePrompt = HALLUCINATION_PROMPTS.find((p) => p.id === promptId);

  useEffect(() => {
    promptIdRef.current = promptId;
  }, [promptId]);

  async function runProbe() {
    if (inFlightRef.current) {
      console.warn("[hallucination-lab] run already in flight, ignoring click");
      return;
    }
    inFlightRef.current = true;
    const myRunId = ++runIdRef.current;
    cancelRef.current = false;

    setError(null);
    setOutput("");
    setTokens(0);
    setStatus("loading");
    setProgressLabel("starting…");

    const currentPrompt =
      HALLUCINATION_PROMPTS.find((p) => p.id === promptIdRef.current) ||
      activePrompt;

    const run = llm.generate(
      {
        modelId: MODEL.id,
        dtype: MODEL.dtype,
        chat: MODEL.chat,
        prompt: currentPrompt.text,
        params: {
          maxNewTokens: 160,
          temperature: 0.8,
          topP: 0.9,
          topK: 40,
          doSample: true,
          repetitionPenalty: 1.1,
        },
      },
      {
        onProgress: (p) => {
          if (runIdRef.current !== myRunId) return;
          if (p.file) {
            const pct = Math.round(p.progress ?? 0);
            setProgress(pct);
            setProgressLabel(`downloading ${p.file}, ${pct}%`);
          } else if (p.status === "queued") {
            setProgressLabel(`server busy, you are #${p.position} in line…`);
          }
        },
        onReady: () => {
          if (runIdRef.current !== myRunId) return;
          setStatus("generating");
        },
        onToken: (text) => {
          if (cancelRef.current) return;
          if (runIdRef.current !== myRunId) return;
          setOutput((s) => s + text);
          setTokens((t) => t + 1);
        },
      }
    );
    runRef.current = run;

    try {
      await run.promise;
    } catch (e) {
      if (runIdRef.current === myRunId && !cancelRef.current) {
        console.error("[hallucination-lab] run failed:", e);
        setError(e?.message || String(e));
      }
    } finally {
      if (runIdRef.current === myRunId) setStatus("idle");
      inFlightRef.current = false;
    }
  }

  function handleStop() {
    cancelRef.current = true;
    runIdRef.current += 1; // invalidate the in-flight run
    inFlightRef.current = false;
    if (runRef.current) runRef.current.cancel();
    setStatus("idle");
  }

  const generating = status === "generating";

  return (
    <SectionCard
      tint="bg-orange-50 border-orange-200"
      number={8}
      eyebrow="hallucination lab"
      title="When the model has no idea, it answers anyway"
      intro="Models don't know what they don't know. They generate fluent, confident text even with no factual basis. These four prompts are traps. Run them and read the output critically, the model will sound plausible while making things up."
    >
      <div className="mb-3 text-xs uppercase tracking-wider text-stone-500">
        🪤 Trap prompts (click any)
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 mb-4">
        {HALLUCINATION_PROMPTS.map((p) => (
          <button
            key={p.id}
            onClick={() => {
              if (inFlightRef.current) {
                cancelRef.current = true;
                runIdRef.current += 1;
                inFlightRef.current = false;
                if (runRef.current) runRef.current.cancel();
                setStatus("idle");
              }
              setPromptId(p.id);
              setOutput("");
              setTokens(0);
              setError(null);
            }}
            className={`text-left p-3 rounded-2xl border-2 text-sm transition ${
              p.id === promptId
                ? "border-accent bg-amber-50 text-stone-900 shadow-sm"
                : "border-stone-200 bg-white text-stone-700 hover:border-accent-soft"
            }`}
          >
            <div className="text-[11px] uppercase tracking-wider text-stone-500 font-semibold mb-0.5">
              {p.title}
            </div>
            <div className="font-mono text-stone-800 text-[13px]">
              "{p.text}"
            </div>
          </button>
        ))}
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-3">
        <button
          onClick={runProbe}
          disabled={status !== "idle"}
          className="px-5 py-2.5 rounded-full bg-accent text-white font-semibold shadow-sm hover:bg-accent-deep transition disabled:opacity-50"
        >
          {status === "loading"
            ? "loading model…"
            : status === "generating"
            ? "generating…"
            : "▶ Run trap"}
        </button>
        {generating && (
          <button
            onClick={handleStop}
            className="px-4 py-2 rounded-full bg-white border-2 border-stone-300 text-stone-700 font-medium hover:border-rose-400 hover:text-rose-600 transition"
          >
            stop
          </button>
        )}
        {tokens > 0 && (
          <span className="text-xs font-mono text-stone-500">
            {tokens} tokens generated
          </span>
        )}
      </div>

      {status === "loading" && (
        <div className="mt-3">
          <div className="text-xs text-stone-500 mb-1">{progressLabel}</div>
          <div className="h-1.5 bg-stone-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-accent-soft to-accent transition-all duration-200"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      <div className="mt-5 grid grid-cols-1 md:grid-cols-2 gap-3">
        <div>
          <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
            🤖 Model output ({MODEL.label})
          </div>
          <div className="bg-white rounded-2xl border-2 border-stone-300 p-4 min-h-[10rem] text-sm leading-relaxed text-stone-800 whitespace-pre-wrap">
            {error ? (
              <span className="text-rose-700 font-mono text-xs">
                ⚠ {error}
              </span>
            ) : output ? (
              <>
                {output}
                {generating && (
                  <span className="inline-block w-1.5 h-4 ml-0.5 bg-accent align-middle animate-pulse" />
                )}
              </>
            ) : (
              <span className="text-stone-400 italic text-xs">
                Press ▶ to see how the model answers
              </span>
            )}
          </div>
        </div>
        <div>
          <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
            🚩 What to question
          </div>
          <div className="bg-rose-50 rounded-2xl border-2 border-rose-200 p-4">
            <ul className="space-y-1.5 text-sm text-stone-800">
              {activePrompt.redFlags.map((flag, i) => (
                <li key={i} className="flex gap-2">
                  <span className="text-rose-500 mt-0.5">●</span>
                  <span>{flag}</span>
                </li>
              ))}
            </ul>
            <div className="mt-3 pt-3 border-t border-rose-200 text-xs text-stone-700 leading-relaxed">
              <span className="font-semibold text-stone-900">
                Why this happens:{" "}
              </span>
              {activePrompt.why}
            </div>
          </div>
        </div>
      </div>

      <Caption>
        The model isn't "lying", it has no concept of truth or knowledge.
        It produces fluent text shaped like whatever its training data
        looked like. The terms "stochastic parrot" and "confabulation"
        describe exactly this. Real LLM-powered products bolt on retrieval
        (RAG), search, or tool use specifically to address this. The raw
        model is not a knowledge source.
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 12, CONTEXT WINDOW (memory limit — self-contained, no model)
// ════════════════════════════════════════════════════════════════════════════

// A deliberately tiny window so the secret falls out after a few messages.
const CTX_WINDOW_TOKENS = 170;

// The very first thing "you" tell the model. The whole demo hinges on whether
// this message is still inside the window when you quiz the model later.
const CTX_SECRET = {
  role: "you",
  text: "Important: remember that my dog's name is Pixel and my flight leaves at 6 AM.",
  tokens: 22,
};

// Filler chit-chat revealed one message at a time. Token counts are rough,
// the way a real tokenizer would score them (~1.3 tokens per word).
const CTX_FILLER = [
  { role: "you", text: "Can you help me figure out what to pack for the trip?", tokens: 14 },
  { role: "bot", text: "Of course. Start with the essentials: clothes for the weather, your chargers, and any travel documents you need.", tokens: 24 },
  { role: "you", text: "It's supposed to be cold and rainy the entire week.", tokens: 13 },
  { role: "bot", text: "Then bring a warm waterproof jacket, a couple of sweaters, waterproof shoes, and a small umbrella. Layers will serve you best.", tokens: 28 },
  { role: "you", text: "Good idea. What about things to do once I'm there?", tokens: 14 },
  { role: "bot", text: "Museums and cafes are great for rainy days. Check opening hours ahead of time, and keep one indoor backup plan for each day.", tokens: 30 },
  { role: "you", text: "Should I book the trains in advance or just buy tickets there?", tokens: 16 },
  { role: "bot", text: "Booking ahead is usually cheaper for long routes, but short local trips are fine to buy on the day.", tokens: 26 },
];

function Section12ContextWindow() {
  const [revealed, setRevealed] = useState(0); // how many filler messages are shown
  const [quizzed, setQuizzed] = useState(false);

  // Oldest → newest. The secret is always index 0.
  const messages = useMemo(
    () => [CTX_SECRET, ...CTX_FILLER.slice(0, revealed)],
    [revealed]
  );

  // Fill the window from the newest message backward; once it's full, older
  // messages have "slipped out" and the model can no longer see them.
  const { inWindow, used } = useMemo(() => {
    const set = new Set();
    let total = 0;
    for (let i = messages.length - 1; i >= 0; i--) {
      if (total + messages[i].tokens <= CTX_WINDOW_TOKENS) {
        total += messages[i].tokens;
        set.add(i);
      } else {
        break;
      }
    }
    return { inWindow: set, used: total };
  }, [messages]);

  const secretRemembered = inWindow.has(0);
  const moreToSend = revealed < CTX_FILLER.length;
  const fillPct = Math.min(100, (used / CTX_WINDOW_TOKENS) * 100);

  const sendNext = () => {
    if (moreToSend) setRevealed((r) => r + 1);
    setQuizzed(false);
  };
  const reset = () => {
    setRevealed(0);
    setQuizzed(false);
  };

  return (
    <SectionCard
      tint="bg-cyan-50 border-cyan-200"
      number={9}
      eyebrow="why it forgets"
      title="It can only remember so much at once"
      intro="A model doesn't keep the whole conversation in mind, it keeps a fixed-size window of the most recent text. Tell it a secret, then keep chatting. Watch the secret slip out of memory once newer messages crowd it out."
    >
      {/* Memory meter */}
      <div className="bg-white rounded-2xl border-2 border-cyan-200 p-4">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs uppercase tracking-wider text-stone-500 font-semibold">
            🧠 Memory in use
          </span>
          <span className="font-mono text-sm text-stone-700">
            {used} / {CTX_WINDOW_TOKENS} tokens
          </span>
        </div>
        <div className="h-3 bg-stone-100 rounded-full overflow-hidden">
          <div
            className={`h-full bar-fill transition-all duration-500 ${
              fillPct > 95
                ? "bg-gradient-to-r from-amber-400 to-rose-400"
                : "bg-gradient-to-r from-cyan-300 to-cyan-500"
            }`}
            style={{ width: `${fillPct}%` }}
          />
        </div>
        <div className="mt-1.5 text-[11px] text-stone-500 italic">
          When the window is full, the oldest messages drop off, the model
          can't see them anymore.
        </div>
      </div>

      {/* The conversation */}
      <div className="mt-5 space-y-2">
        {messages.map((m, i) => {
          const visible = inWindow.has(i);
          const isSecret = i === 0;
          const mine = m.role === "you";
          return (
            <div
              key={`${i}-${m.text.slice(0, 8)}`}
              className={`flex ${mine ? "justify-end" : "justify-start"} animate-chunkIn`}
            >
              <div
                className={`max-w-[80%] rounded-2xl border px-4 py-2.5 text-sm leading-relaxed transition-all duration-500 ${
                  visible
                    ? mine
                      ? "bg-cyan-100 border-cyan-300 text-stone-800"
                      : "bg-white border-stone-200 text-stone-800"
                    : "bg-stone-50 border-stone-200 text-stone-400 line-through opacity-60"
                } ${isSecret ? "ring-2 ring-offset-1 ring-amber-300" : ""}`}
              >
                <div className="flex items-center gap-2 mb-0.5">
                  <span className="text-[10px] uppercase tracking-wider font-semibold opacity-70">
                    {mine ? "you" : "model"}
                  </span>
                  {isSecret && (
                    <span className="text-[10px] font-semibold text-amber-600">
                      🔑 the secret
                    </span>
                  )}
                  {!visible && (
                    <span className="text-[10px] font-semibold text-rose-500">
                      slipped out of memory
                    </span>
                  )}
                </div>
                {m.text}
              </div>
            </div>
          );
        })}
      </div>

      {/* Controls */}
      <div className="mt-5 flex flex-wrap items-center gap-3">
        <button
          onClick={sendNext}
          disabled={!moreToSend}
          className="px-5 py-2.5 rounded-full bg-accent text-white font-semibold shadow-sm hover:bg-accent-deep transition disabled:opacity-50"
        >
          {moreToSend ? "➕ Send the next message" : "conversation finished"}
        </button>
        <button
          onClick={() => setQuizzed(true)}
          className="px-4 py-2 rounded-full bg-white border-2 border-stone-300 text-stone-700 font-medium hover:border-accent-soft transition"
        >
          🧠 Quiz the model
        </button>
        {revealed > 0 && (
          <button
            onClick={reset}
            className="text-sm text-stone-500 hover:text-stone-800 underline underline-offset-2"
          >
            start over
          </button>
        )}
      </div>

      {/* Quiz result */}
      {quizzed && (
        <div
          key={secretRemembered ? "remember" : "forgot"}
          className="mt-5 rounded-2xl border-2 border-stone-200 bg-white/60 p-4 animate-chunkIn"
        >
          <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
            You ask: "What's my dog's name and when is my flight?"
          </div>
          {secretRemembered ? (
            <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-stone-800 text-sm">
              <span className="font-semibold text-emerald-700">✅ The model: </span>
              Your dog's name is Pixel and your flight leaves at 6 AM. Still got
              it, that message is inside the window.
            </div>
          ) : (
            <div className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-stone-800 text-sm">
              <span className="font-semibold text-rose-700">❌ The model: </span>
              Hmm, I don't see that anywhere in our conversation. Could you
              remind me? (The secret scrolled out of the window, so to the model
              it never happened.)
            </div>
          )}
        </div>
      )}

      <Caption>
        This window is why a chatbot can "forget" what you said at the start of
        a long chat, and why pasting a giant document can push your actual
        question out of view. Real models have much larger windows (thousands to
        millions of tokens), but the limit is always there. Everything outside
        it simply doesn't exist to the model, no matter how important it was.
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 10, MULTILINGUAL TOKENIZER
// ════════════════════════════════════════════════════════════════════════════

const LANGUAGE_SAMPLES = [
  { id: "en",    label: "English",    flag: "🇺🇸", text: "I love eating strawberries with cream on a sunny morning." },
  { id: "es",    label: "Spanish",    flag: "🇪🇸", text: "Me encanta comer fresas con crema en una mañana soleada." },
  { id: "fr",    label: "French",     flag: "🇫🇷", text: "J'adore manger des fraises avec de la crème par un matin ensoleillé." },
  { id: "de",    label: "German",     flag: "🇩🇪", text: "Ich esse an einem sonnigen Morgen liebend gerne Erdbeeren mit Sahne." },
  { id: "pt",    label: "Portuguese", flag: "🇵🇹", text: "Adoro comer morangos com creme numa manhã ensolarada." },
  { id: "hi",    label: "Hindi",      flag: "🇮🇳", text: "मुझे एक धूप वाली सुबह क्रीम के साथ स्ट्रॉबेरी खाना बहुत पसंद है।" },
  { id: "ar",    label: "Arabic",     flag: "🇸🇦", text: "أحب أكل الفراولة مع الكريمة في صباح مشمس." },
  { id: "zh",    label: "Chinese",    flag: "🇨🇳", text: "我喜欢在阳光明媚的早晨吃带奶油的草莓。" },
  { id: "ja",    label: "Japanese",   flag: "🇯🇵", text: "私は晴れた朝にクリームを添えたいちごを食べるのが大好きです。" },
  { id: "ko",    label: "Korean",     flag: "🇰🇷", text: "나는 화창한 아침에 크림과 함께 딸기를 먹는 것을 좋아합니다." },
  { id: "ru",    label: "Russian",    flag: "🇷🇺", text: "Я люблю есть клубнику со сливками солнечным утром." },
  { id: "emoji", label: "Emoji",      flag: "😀", text: "🍓 + 🍦 + ☀️ = 😋😋😋" },
];

// Live translation via free public endpoints — lets the multilingual-cost demo
// translate the user's OWN text instead of only the canned samples. Google's
// unofficial gtx endpoint is primary (auto-detects the source language, best
// quality, emoji-safe); MyMemory is a CORS-friendly fallback for when Google
// rate-limits or is blocked. No API key required for either.
async function translateText(text, targetCode, signal) {
  const q = text.trim();
  if (!q) return "";

  // 1) Google translate (gtx). sl=auto detects the source language.
  try {
    const url =
      "https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=" +
      encodeURIComponent(targetCode) +
      "&dt=t&q=" +
      encodeURIComponent(q);
    const res = await fetch(url, { signal });
    if (res.ok) {
      const data = await res.json();
      // data[0] is an array of [translatedSegment, originalSegment, …] chunks.
      const out = Array.isArray(data && data[0])
        ? data[0].map((seg) => (seg && seg[0]) || "").join("")
        : "";
      if (out.trim()) return out;
    }
  } catch (e) {
    if (e && e.name === "AbortError") throw e;
    // any other failure → fall through to MyMemory
  }

  // 2) MyMemory fallback. It has no reliable auto-detect, so assume English
  // source (the common case for text typed into this demo).
  const url =
    "https://api.mymemory.translated.net/get?q=" +
    encodeURIComponent(q) +
    "&langpair=en|" +
    encodeURIComponent(targetCode);
  const res = await fetch(url, { signal });
  if (!res.ok)
    throw new Error("translation service unavailable (" + res.status + ")");
  const data = await res.json();
  const out = data && data.responseData && data.responseData.translatedText;
  if (!out) throw new Error("no translation returned");
  return out;
}

// Split generated text into the part that ends on a finished sentence and the
// unfinished tail after it. If no sentence has ended yet, everything is tail.
function splitUnfinished(text) {
  const re = /[.!?…]["'”’)\]]*(?=\s|$)/g;
  let end = -1;
  let m;
  while ((m = re.exec(text))) end = m.index + m[0].length;
  if (end === text.length) return { whole: text, tail: "" };
  if (end === -1) return { whole: "", tail: text };
  return { whole: text.slice(0, end), tail: text.slice(end) };
}

function Section10MultilingualTokens() {
  const [activeId, setActiveId] = useState("en");
  const [text, setText] = useState(LANGUAGE_SAMPLES[0].text);
  const [translating, setTranslating] = useState(false);
  const [translateError, setTranslateError] = useState(null);
  const translateReqRef = useRef(0);
  const translateAbortRef = useRef(null);

  // text is "custom" once the user types something that no longer matches
  // the currently-loaded sample. Used to dim chip highlights + show a badge.
  const activeSample = LANGUAGE_SAMPLES.find((s) => s.id === activeId);
  const isCustom = !!activeSample && text !== activeSample.text;

  const { data: tkData, error: tkErr, loading: tkLoad } = useTokenize(
    HF_MODEL_IDS,
    useMemo(() => [text], [text])
  );

  async function pickSample(s) {
    setActiveId(s.id);
    setTranslateError(null);

    // Not custom → text still matches a curated sample, so swap in this
    // language's hand-written version (instant, highest quality).
    if (!isCustom) {
      setText(s.text);
      return;
    }

    // Emoji isn't a real translation target — just load its canned sample.
    if (s.id === "emoji") {
      setText(s.text);
      return;
    }

    // Custom text → translate it live into the picked language so the token
    // counts compare the SAME meaning across languages. Cancel any in-flight
    // request and tag this one so a stale response (from rapid chip clicks)
    // can't overwrite newer text.
    if (translateAbortRef.current) translateAbortRef.current.abort();
    const controller = new AbortController();
    translateAbortRef.current = controller;
    const reqId = ++translateReqRef.current;

    setTranslating(true);
    try {
      const translated = await translateText(text, s.id, controller.signal);
      if (reqId === translateReqRef.current) setText(translated);
    } catch (e) {
      if (e && e.name === "AbortError") return; // superseded by a newer click
      if (reqId === translateReqRef.current)
        setTranslateError(e?.message || "translation failed");
    } finally {
      if (reqId === translateReqRef.current) setTranslating(false);
    }
  }

  // Baseline = current text counted by GPT-2 tokenizer (English-heavy).
  const tokenCounts = useMemo(() => {
    const out = {};
    for (const m of HF_MODELS) {
      if (tkData && tkData[m.id]) out[m.id] = tkData[m.id][0].length;
    }
    return out;
  }, [tkData]);

  const allCounts = Object.values(tokenCounts).filter(
    (n) => typeof n === "number"
  );
  const maxCount = allCounts.length > 0 ? Math.max(...allCounts) : 1;
  const wordCount = text.trim().split(/\s+/).filter(Boolean).length || 1;

  return (
    <SectionCard
      tint="bg-emerald-50 border-emerald-200"
      number={6}
      eyebrow="multilingual cost"
      title="Why typing in your own language costs more"
      intro="Tokens are the unit of compute. Most tokenizers were trained mostly on English. Pasting the same sentence in another language can use 2 to 10 times more tokens, which means 2 to 10x the price and latency. Pick a language and see for yourself."
    >
      <div className="flex items-baseline justify-between mb-2 gap-2 flex-wrap">
        <label
          htmlFor="multilingual-input"
          className="text-sm font-semibold text-stone-700"
        >
          ✍️ Type or paste any text (any language)
        </label>
        {translating ? (
          <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-sky-100 text-sky-800 border border-sky-200">
            translating…
          </span>
        ) : (
          isCustom && (
            <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-amber-100 text-amber-800 border border-amber-200">
              custom text · click a language to translate
            </span>
          )
        )}
      </div>
      <textarea
        id="multilingual-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={3}
        className="w-full bg-white border-2 border-stone-200 hover:border-stone-300 focus:border-accent rounded-2xl px-4 py-3 text-base text-stone-900 outline-none transition resize-y"
        placeholder="Start typing here, or pick a sample below…"
      />

      <div className="mt-4 flex items-baseline justify-between gap-2 flex-wrap mb-2">
        <span className="text-xs uppercase tracking-wider text-stone-500">
          📚 Language samples
          {isCustom && (
            <span className="ml-2 normal-case tracking-normal text-stone-400 italic">
              (click one to translate your text into it)
            </span>
          )}
        </span>
        {isCustom && activeSample && (
          <button
            type="button"
            onClick={() => setText(activeSample.text)}
            className="text-xs px-2.5 py-1 rounded-full bg-white border border-stone-300 text-stone-700 hover:border-accent hover:text-accent-deep transition font-semibold"
          >
            ↻ Load {activeSample.label} sample
          </button>
        )}
      </div>
      <div className="flex flex-wrap gap-2 mb-1">
        {LANGUAGE_SAMPLES.map((s) => (
          <button
            key={s.id}
            onClick={() => pickSample(s)}
            disabled={translating}
            className={`px-3 py-1.5 rounded-full border-2 text-sm font-semibold transition disabled:opacity-50 disabled:cursor-wait ${
              s.id === activeId
                ? isCustom
                  ? "border-stone-400 bg-stone-50 text-stone-700"
                  : "border-accent bg-amber-50 text-stone-900 shadow-sm"
                : "border-stone-200 bg-white text-stone-700 hover:border-accent-soft"
            }`}
            title={
              isCustom
                ? s.id === "emoji"
                  ? "Load the emoji sample"
                  : `Translate your text into ${s.label}`
                : `Load the ${s.label} sample`
            }
          >
            <span className="mr-1.5">{s.flag}</span>
            {s.label}
            {translating && s.id === activeId && (
              <span className="ml-1.5 opacity-70">…</span>
            )}
          </button>
        ))}
      </div>
      {translateError && (
        <p className="mt-2 text-xs text-rose-600">
          ⚠ {translateError} — translation services can rate-limit; try again in
          a moment or edit the text manually.
        </p>
      )}

      <div className="mt-5 bg-white rounded-2xl border-2 border-stone-200 p-4">
        <div className="flex items-baseline justify-between mb-3">
          <div className="text-xs uppercase tracking-wider text-stone-500">
            Token count per model
          </div>
          <div className="text-xs text-stone-500 font-mono">
            {wordCount} {wordCount === 1 ? "word" : "words"} of text
          </div>
        </div>
        <div className="space-y-2.5">
          {HF_MODELS.map((m) => {
            const count = tokenCounts[m.id];
            const loading = tkLoad;
            const err = tkErr;
            if (count == null) {
              return (
                <div
                  key={m.id}
                  className="text-xs text-stone-400 italic flex justify-between"
                >
                  <span className="font-semibold text-stone-700">{m.label}</span>
                  <span>
                    {err
                      ? `failed: ${err}`
                      : loading
                      ? "loading tokenizer…"
                      : "…"}
                  </span>
                </div>
              );
            }
            const ratio = count / wordCount;
            const barWidth = maxCount > 0 ? (count / maxCount) * 100 : 0;
            return (
              <div key={m.id}>
                <div className="flex items-baseline justify-between mb-1 text-sm">
                  <span className="font-semibold text-stone-800">
                    {m.label}
                  </span>
                  <span className="font-mono text-xs text-stone-600">
                    {count} tokens · {ratio.toFixed(2)} per word
                  </span>
                </div>
                <div className="h-3 bg-stone-100 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-emerald-300 to-emerald-500"
                    style={{ width: `${barWidth}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-5 pt-4 border-t border-stone-100 text-sm text-stone-700 leading-relaxed">
          <div className="font-semibold text-stone-900 mb-1">
            💸 Why this matters
          </div>
          <p>
            APIs charge per token. The sample sentence is{" "}
            <span className="font-mono">11</span> tokens in English but{" "}
            <span className="font-mono">100</span> in Hindi on DistilGPT-2, so
            the Hindi user pays about 9x more for the same meaning, and waits
            longer. Qwen's tokenizer cuts that Hindi count to{" "}
            <span className="font-mono">58</span>; SmolLM2's barely helps (
            <span className="font-mono">72</span>).
          </p>
        </div>

        {/* Measured with the real tokenizers (transformers.js), Nov 2026. If
            HF_MODELS changes, re-check these splits before keeping them. */}
        <div className="mt-4 pt-4 border-t border-stone-100 text-sm text-stone-700 leading-relaxed">
          <div className="font-semibold text-stone-900 mb-1">
            🔍 Why do the models give different counts?
          </div>
          <p>
            Each model has its <em>own</em> tokenizer, a fixed vocabulary of
            text pieces learned from its training data. Pieces that showed up
            often become single tokens; anything rare is left in small
            fragments, down to raw bytes. So the count depends on what each
            model read:
          </p>
          <ul className="mt-2 space-y-1 list-disc pl-5">
            <li>
              <strong>DistilGPT-2</strong> (~50k pieces, English web text).
              Hindi and Chinese barely appeared, so their characters are split
              into raw bytes, about 3 tokens per character.
            </li>
            <li>
              <strong>SmolLM2</strong> (~49k pieces, mostly English). Newer,
              but its vocabulary is just as small and English-focused, so it
              is only a little better.
            </li>
            <li>
              <strong>Qwen2.5</strong> (~151k pieces, lots of Chinese and
              other languages). A vocabulary 3x bigger has room for whole
              foreign word pieces.
            </li>
          </ul>
          <p className="mt-2">
            Example, Russian <span className="font-mono">клубнику</span>{" "}
            ("strawberries"): DistilGPT-2 needs{" "}
            <span className="font-mono">10</span> tokens, SmolLM2{" "}
            <span className="font-mono">7</span>, Qwen just{" "}
            <span className="font-mono">3</span> (
            <span className="font-mono">клуб · ни · ку</span>). In English,
            all three keep <span className="font-mono">strawberries</span> as
            one token, which is why English counts match across models.
          </p>
        </div>
      </div>

      <Caption>
        This is a real fairness issue in commercial AI. Tokenizers trained
        mainly on English text encode English compactly (often 1 word ≈ 1
        token) but treat other languages letter-by-letter, sometimes
        byte-by-byte. Users typing in Hindi or Chinese effectively pay a tax
        for using their own language. That's why "low-resource language"
        support is an active research area, not just a translation problem.
      </Caption>
    </SectionCard>
  );
}

// ════════════════════════════════════════════════════════════════════════════
// SECTION 11, SENTIMENT NEURAL NETWORK VISUALIZER (Advanced)
// ════════════════════════════════════════════════════════════════════════════

const SENTIMENT_MODEL_ID =
  "Xenova/distilbert-base-uncased-finetuned-sst-2-english";

const SENTIMENT_EXAMPLES = [
  "I love this movie, it was absolutely amazing!",
  "Worst experience ever. Terrible food and rude staff.",
  "It was okay I guess, nothing special.",
  "Stunning visuals and a heartbreaking story.",
  "Boring, predictable, way too long.",
  "Surprisingly delightful, especially the second half.",
];

// Simple deterministic pseudo-random based on a string, so edge "weights" in
// the diagram stay stable per input (no flicker on re-render).
function hashStr(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
function seededRand(seed) {
  let x = seed || 1;
  return () => {
    x = Math.imul(x ^ (x >>> 15), 2246822507);
    x = Math.imul(x ^ (x >>> 13), 3266489909);
    x ^= x >>> 16;
    return (x >>> 0) / 4294967296;
  };
}

const DEFAULT_DECISION_PARAMS = { temperature: 1, posBias: 0, neutralZone: 0 };

function Section11SentimentNet() {
  const [text, setText] = useState(SENTIMENT_EXAMPLES[0]);
  const [status, setStatus] = useState("idle"); // idle | loading | running
  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const [error, setError] = useState(null);
  // Raw model output, only changes on Analyze.
  const [rawResult, setRawResult] = useState(null);
  // Decision parameters applied AFTER the model — change live without re-running.
  const [params, setParams] = useState(DEFAULT_DECISION_PARAMS);
  const [animKey, setAnimKey] = useState(0);
  // Text of the last successful Analyze, so re-running the SAME sentence can
  // keep the dials where the user put them.
  const analyzedText = useRef(null);

  async function analyze() {
    if (!text.trim()) return;
    setError(null);
    setStatus("loading");
    setProgressLabel("preparing…");
    setProgress(0);
    try {
      // The worker tokenizes, runs the DistilBERT forward pass, and returns
      // plain data: per-token list, raw logits, and the label names.
      const result = await llm.classify(
        { modelId: SENTIMENT_MODEL_ID, dtype: "q8", text },
        {
          onProgress: (p) => {
            if (p.file) {
              const pct = Math.round(p.progress ?? 0);
              setProgress(pct);
              setProgressLabel(`downloading ${p.file}, ${pct}%`);
            } else if (p.status === "queued") {
              setProgressLabel(`server busy, you are #${p.position} in line…`);
            }
          },
          onReady: () => setStatus("running"),
        }
      ).promise;

      setRawResult(result); // { tokens, rawLogits, labels }
      // Start each NEW sentence from neutral dials — otherwise a big bias left
      // over from a confident sentence would silently pre-flip a softer one
      // (the bias slider's range is scaled per sentence, so a carried-over
      // value could also sit outside the new range). Re-analyzing the same
      // sentence keeps your dials; "Reset dials" is always there to clear them.
      const sameSentence = analyzedText.current === text;
      analyzedText.current = text;
      if (!sameSentence) setParams(DEFAULT_DECISION_PARAMS);
      setAnimKey((k) => k + 1);
      setStatus("idle");
    } catch (e) {
      console.error(e);
      setError(e?.message || String(e));
      setStatus("idle");
    }
  }

  // Apply temperature + positive bias to the raw logits, run softmax,
  // then check the neutral-zone gap to decide whether to mark as NEUTRAL.
  const display = useMemo(() => {
    if (!rawResult) return null;
    const { tokens, rawLogits, labels } = rawResult;
    const posIdx = labels.findIndex((l) => l === "POSITIVE");
    const T = Math.max(0.05, params.temperature);

    const adjLogits = rawLogits.map((l, i) => {
      let v = l;
      if (i === posIdx) v += params.posBias;
      return v / T;
    });

    const maxL = Math.max(...adjLogits);
    const exps = adjLogits.map((l) => Math.exp(l - maxL));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sumExps);

    const sorted = [...probs].sort((a, b) => b - a);
    const gap = sorted[0] - sorted[1];
    const isNeutral = params.neutralZone > 0 && gap < params.neutralZone;
    const prediction = probs.indexOf(Math.max(...probs));

    return {
      tokens,
      labels,
      rawLogits,
      adjLogits,
      exps,
      sumExps,
      probs,
      prediction,
      isNeutral,
      gap,
    };
  }, [rawResult, params]);

  // The original (no slider edits) prediction — used to compare against display.
  const original = useMemo(() => {
    if (!rawResult) return null;
    const { rawLogits, labels } = rawResult;
    const maxL = Math.max(...rawLogits);
    const exps = rawLogits.map((l) => Math.exp(l - maxL));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sumExps);
    return {
      prediction: probs.indexOf(Math.max(...probs)),
      label: labels[probs.indexOf(Math.max(...probs))],
      probs,
    };
  }, [rawResult]);

  // Auto-scale the Positive-bias slider to THIS sentence's confidence. To flip
  // the verdict, posBias must cross the raw NEG−POS logit gap; SST-2 is often
  // very confident (gap 5–10+), so a fixed ±10 can't override it. Sizing the
  // range to the gap (+ headroom) guarantees the extremes always flip, which is
  // the whole point of the demo. Floor at ±5 so soft sentences still feel live.
  const biasRange = useMemo(() => {
    if (!rawResult) return 10;
    const posIdx = rawResult.labels.findIndex((l) => l === "POSITIVE");
    const negIdx = rawResult.labels.findIndex((l) => l === "NEGATIVE");
    if (posIdx < 0 || negIdx < 0) return 10;
    const rawGap = Math.abs(
      rawResult.rawLogits[negIdx] - rawResult.rawLogits[posIdx]
    );
    return Math.max(5, Math.ceil(rawGap) + 2);
  }, [rawResult]);

  const busy = status !== "idle";
  const paramsChanged =
    params.temperature !== DEFAULT_DECISION_PARAMS.temperature ||
    params.posBias !== DEFAULT_DECISION_PARAMS.posBias ||
    params.neutralZone !== DEFAULT_DECISION_PARAMS.neutralZone;
  const decisionChanged =
    display &&
    original &&
    (display.isNeutral || display.prediction !== original.prediction);

  return (
    <SectionCard
      tint="bg-indigo-50 border-indigo-200"
      number={12}
      eyebrow="expert · neural network"
      title="Watch a neural network make a decision"
      intro="Every Transformer ends the same way: layers crunch your text into numbers, the final layer produces one raw score (logit) per possible answer, and softmax turns those scores into a probability distribution. Here it is live, on a real DistilBERT sentiment classifier. Then play with the decision dials below to see how post-processing changes the verdict."
    >
      <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
        💬 Try a sentence (click to load)
      </div>
      <div className="flex flex-wrap gap-2 mb-4">
        {SENTIMENT_EXAMPLES.map((ex) => (
          <button
            key={ex}
            onClick={() => setText(ex)}
            disabled={busy}
            className={`text-left px-3 py-1.5 rounded-full border-2 text-xs font-mono transition disabled:opacity-50 ${
              text === ex
                ? "border-accent bg-amber-50 text-stone-900 shadow-sm"
                : "border-stone-200 bg-white text-stone-700 hover:border-accent-soft"
            }`}
          >
            "{ex.length > 50 ? ex.slice(0, 50) + "…" : ex}"
          </button>
        ))}
      </div>

      <label
        htmlFor="sentiment-input"
        className="block text-sm font-semibold text-stone-700 mb-2"
      >
        ✍️ Or type your own
      </label>
      <textarea
        id="sentiment-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={2}
        disabled={busy}
        className="w-full bg-white border-2 border-stone-200 hover:border-stone-300 focus:border-accent rounded-2xl px-4 py-3 text-base text-stone-900 outline-none transition disabled:opacity-60 resize-y"
        placeholder="Write a sentence to classify…"
      />

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button
          onClick={analyze}
          disabled={busy || !text.trim()}
          className="px-5 py-2.5 rounded-full bg-accent text-white font-semibold shadow-sm hover:bg-accent-deep transition disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {status === "loading"
            ? "loading model…"
            : status === "running"
            ? "running…"
            : "🧠 Analyze"}
        </button>
        {error && (
          <span className="text-xs text-rose-700 font-mono">⚠ {error}</span>
        )}
      </div>

      {status === "loading" && (
        <div className="mt-3 bg-white rounded-2xl border border-stone-200 p-3">
          <div className="text-xs text-stone-600 mb-1">{progressLabel}</div>
          <div className="h-1.5 bg-stone-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-accent-soft to-accent transition-all duration-200"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      {display && (
        <>
          {/* Decision controls — re-shape logits without re-running the model */}
          <div className="mt-6 bg-white rounded-2xl border-2 border-stone-200 p-4">
            <div className="flex items-baseline justify-between mb-3 gap-2 flex-wrap">
              <div className="text-xs uppercase tracking-wider text-stone-500">
                🎛️ Decision dials (change how the output gets interpreted, no re-run needed)
              </div>
              {paramsChanged && (
                <button
                  onClick={() => setParams(DEFAULT_DECISION_PARAMS)}
                  className="text-xs text-stone-500 hover:text-accent-deep underline underline-offset-2"
                >
                  reset to defaults
                </button>
              )}
            </div>
            <DecisionDial
              label="Temperature"
              symbol="T"
              value={params.temperature}
              min={0.1}
              max={3}
              step={0.05}
              fmt={(v) => v.toFixed(2)}
              onChange={(v) => setParams((p) => ({ ...p, temperature: v }))}
              tip="Divides logits before softmax. Low T (e.g. 0.3) sharpens, the model becomes very confident. High T (e.g. 2.0) flattens, predictions get closer to 50/50."
            />
            <DecisionDial
              label="Positive bias"
              symbol="b"
              value={params.posBias}
              min={-biasRange}
              max={biasRange}
              step={0.1}
              fmt={(v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2))}
              onChange={(v) => setParams((p) => ({ ...p, posBias: v }))}
              tip="Adds a constant to the POSITIVE logit before softmax: drag right to push toward POSITIVE, left toward NEGATIVE. The slider auto-scales to this sentence, so dragging it to either end is always enough to flip the verdict — watch the result below change."
            />
            <DecisionDial
              label="Neutral zone"
              symbol="δ"
              value={params.neutralZone}
              min={0}
              max={0.95}
              step={0.01}
              fmt={(v) => v.toFixed(2)}
              onChange={(v) => setParams((p) => ({ ...p, neutralZone: v }))}
              tip="If the gap between top probability and runner-up is smaller than this, mark the output as NEUTRAL instead of picking a side. 0 disables this."
            />
            <div className="mt-2 text-[11px] text-stone-500 font-mono space-y-0.5">
              <div>
                current gap between top two probabilities ={" "}
                <span className="text-stone-700">{display.gap.toFixed(3)}</span>
                {display.isNeutral && (
                  <span className="ml-2 text-amber-700">
                    &lt; δ → forced NEUTRAL
                  </span>
                )}
              </div>
              {(() => {
                // Positive-bias value at which POSITIVE and NEGATIVE tie. Past
                // it the verdict flips; the slider's range always covers it.
                const posIdx = rawResult.labels.findIndex(
                  (l) => l === "POSITIVE"
                );
                const negIdx = rawResult.labels.findIndex(
                  (l) => l === "NEGATIVE"
                );
                if (posIdx < 0 || negIdx < 0) return null;
                const flipAt =
                  rawResult.rawLogits[negIdx] - rawResult.rawLogits[posIdx];

                if (display.isNeutral) {
                  return (
                    <div className="text-amber-700">
                      neutral-zone dial is overriding the verdict — lower δ to
                      let POSITIVE / NEGATIVE through.
                    </div>
                  );
                }
                // Model leans NEGATIVE at bias 0 (flipAt &gt; 0) → push bias up
                // to reach POSITIVE; leans POSITIVE (flipAt &lt; 0) → push down.
                if (flipAt > 0) {
                  const flipped = params.posBias > flipAt;
                  return (
                    <div className={flipped ? "text-emerald-700" : "text-stone-600"}>
                      {flipped
                        ? `flipped to POSITIVE ✓ (bias passed +${flipAt.toFixed(
                            2
                          )})`
                        : `set Positive bias to about +${flipAt.toFixed(
                            2
                          )} or higher to flip this to POSITIVE`}
                    </div>
                  );
                }
                const flipped = params.posBias < flipAt;
                return (
                  <div className={flipped ? "text-rose-700" : "text-stone-600"}>
                    {flipped
                      ? `flipped to NEGATIVE ✓ (bias passed ${flipAt.toFixed(
                          2
                        )})`
                      : `set Positive bias to about ${flipAt.toFixed(
                          2
                        )} or lower to flip this to NEGATIVE`}
                  </div>
                );
              })()}
            </div>
          </div>

          <div className="mt-6">
            <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
              🕸️ The network (real tokens + real output, hidden layers
              illustrated)
            </div>
            <SentimentNetworkDiagram result={display} animKey={animKey} />
          </div>

          <div className="mt-6">
            <div className="text-xs uppercase tracking-wider text-stone-500 mb-2">
              🔬 The softmax math (after your decision dials)
            </div>
            <SoftmaxBreakdown
              result={display}
              animKey={`${animKey}-${params.temperature}-${params.posBias}-${params.neutralZone}`}
            />
          </div>

          <div className="mt-5 bg-white rounded-2xl border-2 border-stone-200 p-4 text-sm">
            {(() => {
              const now = display.isNeutral
                ? "NEUTRAL"
                : display.labels[display.prediction];
              const nowPositive =
                !display.isNeutral &&
                display.labels[display.prediction] === "POSITIVE";
              const nowColor = display.isNeutral
                ? "text-stone-600"
                : nowPositive
                ? "text-emerald-700"
                : "text-rose-700";
              return (
                <>
                  <span className="text-stone-500">Final prediction: </span>
                  {/* key on the verdict so the badge re-pops every time it flips */}
                  <span
                    key={now}
                    className={`inline-block font-bold animate-popUp ${nowColor}`}
                  >
                    {now}
                  </span>
                  <span className="ml-2 text-stone-600 font-mono text-xs">
                    (top prob {(Math.max(...display.probs) * 100).toFixed(1)}%
                    {display.isNeutral &&
                      `, gap only ${display.gap.toFixed(3)}`}
                    )
                  </span>
                  {decisionChanged && (
                    <div
                      key={`flip-${now}`}
                      className="mt-3 rounded-xl border-2 border-amber-300 bg-amber-50 p-3 animate-popUp"
                    >
                      <div className="font-bold text-stone-900 flex items-center gap-2 flex-wrap">
                        <span
                          className={
                            original.label === "POSITIVE"
                              ? "text-emerald-700"
                              : "text-rose-700"
                          }
                        >
                          {original.label}
                        </span>
                        <span className="text-stone-400">→</span>
                        <span className={nowColor}>{now}</span>
                        <span className="ml-1 text-amber-800">
                          you flipped the verdict!
                        </span>
                      </div>
                      <div className="mt-1 text-xs text-stone-700 leading-snug">
                        On its own the model read this as{" "}
                        <b>{original.label}</b> and was{" "}
                        {(
                          original.probs[original.prediction] * 100
                        ).toFixed(0)}
                        % sure. You didn't change the model — you changed how
                        its answer gets interpreted, and that was enough to
                        report <b>{now}</b> instead.
                      </div>
                    </div>
                  )}
                </>
              );
            })()}
          </div>
        </>
      )}

      <Caption>
        Behind the scenes: DistilBERT (a 67MB compressed Transformer)
        embedded your tokens into 768-dimensional vectors, ran them through
        6 transformer layers of attention + feed-forward math, took the
        [CLS] vector at the end, and projected it to{" "}
        <span className="font-mono">{display?.labels.length ?? 2}</span> raw
        scores. Those are the logits. Softmax (exp, normalize) turns them
        into probabilities. The dials above are post-processing tricks that
        real systems often layer on top: temperature scaling, class bias
        terms, and abstention thresholds. The model didn't change, but the
        verdict can flip.
      </Caption>
    </SectionCard>
  );
}

function DecisionDial({ label, symbol, value, min, max, step, fmt, onChange, tip }) {
  return (
    <div className="mb-3 last:mb-0">
      <div className="flex items-center justify-between mb-1 gap-2">
        <label className="text-sm font-semibold text-stone-800">
          {label}{" "}
          <span className="font-mono text-stone-500 font-normal">({symbol})</span>
        </label>
        <span className="font-mono text-sm text-accent-deep font-bold">
          {fmt(value)}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full"
      />
      <div className="text-xs text-stone-600 mt-1 leading-snug italic">{tip}</div>
    </div>
  );
}

function SentimentNetworkDiagram({ result, animKey }) {
  const { tokens, adjLogits, probs, labels, prediction, isNeutral } = result;
  // Cap tokens shown so the diagram stays readable on long inputs.
  const MAX_TOKENS = 9;
  const shown =
    tokens.length <= MAX_TOKENS
      ? tokens
      : [
          ...tokens.slice(0, 4),
          { id: -1, text: `+${tokens.length - 7} more`, ellipsis: true },
          ...tokens.slice(-3),
        ];

  const W = 880;
  const H = 400;
  const INPUT_X = 70;
  const HIDDEN_XS = [230, 380, 530];
  const OUTPUT_X = 680;
  const HIDDEN_PER_COL = 5;

  const yFor = (i, n) =>
    n === 1 ? H / 2 : 40 + (i * (H - 80)) / (n - 1);

  // Real outputs occupy upper 70% so the virtual NEUTRAL node has clear
  // vertical separation below them.
  const yForOutputs = (i, n) => {
    const top = 55;
    const bot = H - 130;
    return n === 1 ? (top + bot) / 2 : top + (i * (bot - top)) / (n - 1);
  };

  const inputPos = shown.map((_, i) => ({ x: INPUT_X, y: yFor(i, shown.length) }));
  const hiddenPos = HIDDEN_XS.map((x) =>
    Array(HIDDEN_PER_COL)
      .fill(0)
      .map((_, i) => ({ x, y: yFor(i, HIDDEN_PER_COL) }))
  );
  const outputPos = labels.map((_, i) => ({
    x: OUTPUT_X,
    y: yForOutputs(i, labels.length),
  }));
  // Virtual NEUTRAL "third output" — sits well below the real outputs.
  const neutralPos = { x: OUTPUT_X, y: H - 40 };

  // Stable per-input pseudo-random for "edge weights" (visual only).
  const rand = useMemo(
    () => seededRand(hashStr(tokens.map((t) => t.id).join(","))),
    [tokens]
  );
  const weights = useMemo(() => {
    const out = {
      e1: inputPos.map(() => hiddenPos[0].map(() => rand() * 0.7 + 0.1)),
      e2: hiddenPos[0].map(() => hiddenPos[1].map(() => rand() * 0.7 + 0.1)),
      e3: hiddenPos[1].map(() => hiddenPos[2].map(() => rand() * 0.7 + 0.1)),
      e4: hiddenPos[2].map(() => outputPos.map(() => rand() * 0.7 + 0.1)),
      eN: hiddenPos[2].map(() => rand() * 0.5 + 0.2),
    };
    // Boost edges into the winning output (or NEUTRAL) so the "path to the
    // answer" visually emphasizes itself.
    if (isNeutral) {
      out.e4 = out.e4.map((row) => row.map((w) => w * 0.3));
      out.eN = out.eN.map((w) => Math.min(1, w + 0.45));
    } else {
      out.e4 = out.e4.map((row) =>
        row.map((w, j) => (j === prediction ? Math.min(1, w + 0.4) : w * 0.35))
      );
      out.eN = out.eN.map((w) => w * 0.25);
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tokens, prediction, isNeutral]);

  function edgeLine(a, b, w, key, delay) {
    const opacity = 0.1 + w * 0.6;
    const stroke = w > 0.55 ? "#6366f1" : "#a5b4fc";
    return (
      <line
        key={key}
        x1={a.x}
        y1={a.y}
        x2={b.x}
        y2={b.y}
        stroke={stroke}
        strokeOpacity={opacity}
        strokeWidth={0.4 + w * 1.8}
        style={{
          animation: `nnEdgeIn 600ms ease-out both`,
          animationDelay: `${delay}ms`,
        }}
      />
    );
  }

  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-3 overflow-x-auto">
      <style>{`
        @keyframes nnEdgeIn {
          from { stroke-opacity: 0; stroke-dasharray: 4 6; }
          to   { stroke-opacity: var(--target, 0.5); stroke-dasharray: 0 0; }
        }
        @keyframes nnNodeIn {
          from { opacity: 0; transform: scale(0.4); }
          to   { opacity: 1; transform: scale(1); }
        }
        .nn-node {
          transform-origin: center;
          animation: nnNodeIn 320ms cubic-bezier(0.34,1.56,0.64,1) both;
        }
        @keyframes nnPulse {
          0%   { offset-distance: 0%;   opacity: 0; }
          10%  { opacity: 1; }
          90%  { opacity: 1; }
          100% { offset-distance: 100%; opacity: 0; }
        }
      `}</style>
      <svg
        key={animKey}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto"
        preserveAspectRatio="xMidYMid meet"
      >
        {/* Column labels */}
        <g className="text-[11px] fill-stone-500 font-mono">
          <text x={INPUT_X} y={20} textAnchor="middle">tokens</text>
          <text x={HIDDEN_XS[0]} y={20} textAnchor="middle">hidden 1</text>
          <text x={HIDDEN_XS[1]} y={20} textAnchor="middle">hidden 2</text>
          <text x={HIDDEN_XS[2]} y={20} textAnchor="middle">hidden 3</text>
          <text x={OUTPUT_X} y={20} textAnchor="middle">logits</text>
        </g>

        {/* Edges: input → hidden1 */}
        {inputPos.map((a, i) =>
          hiddenPos[0].map((b, j) =>
            edgeLine(a, b, weights.e1[i][j], `e1-${i}-${j}`, 50 + i * 20)
          )
        )}
        {/* Edges: hidden1 → hidden2 */}
        {hiddenPos[0].map((a, i) =>
          hiddenPos[1].map((b, j) =>
            edgeLine(a, b, weights.e2[i][j], `e2-${i}-${j}`, 180 + i * 20)
          )
        )}
        {/* Edges: hidden2 → hidden3 */}
        {hiddenPos[1].map((a, i) =>
          hiddenPos[2].map((b, j) =>
            edgeLine(a, b, weights.e3[i][j], `e3-${i}-${j}`, 320 + i * 20)
          )
        )}
        {/* Edges: hidden3 → output (highlight path to winner) */}
        {hiddenPos[2].map((a, i) =>
          outputPos.map((b, j) =>
            edgeLine(a, b, weights.e4[i][j], `e4-${i}-${j}`, 460 + i * 20)
          )
        )}

        {/* Input nodes — real tokens */}
        {inputPos.map((p, i) => {
          const tok = shown[i];
          const isCls = tok.text === "[CLS]" || tok.text === "·[CLS]";
          const isSep = tok.text === "[SEP]" || tok.text === "·[SEP]";
          const isSpecial = tok.special || isCls || isSep;
          return (
            <g key={`tok-${i}`} className="nn-node" style={{ animationDelay: `${i * 60}ms` }}>
              <circle
                cx={p.x}
                cy={p.y}
                r={14}
                fill={isSpecial ? "#fef3c7" : "#fff"}
                stroke={isSpecial ? "#f59e0b" : "#94a3b8"}
                strokeWidth={2}
              />
              <text
                x={p.x + 22}
                y={p.y + 4}
                className="text-[12px] fill-stone-800 font-mono"
              >
                {tok.text.length > 12 ? tok.text.slice(0, 12) + "…" : tok.text}
              </text>
            </g>
          );
        })}

        {/* Hidden nodes */}
        {hiddenPos.map((col, ci) =>
          col.map((p, i) => (
            <circle
              key={`h-${ci}-${i}`}
              cx={p.x}
              cy={p.y}
              r={10}
              fill="#eef2ff"
              stroke="#6366f1"
              strokeWidth={1.5}
              className="nn-node"
              style={{ animationDelay: `${150 + ci * 130 + i * 30}ms` }}
            />
          ))
        )}

        {/* Edges: hidden3 → NEUTRAL virtual node */}
        {hiddenPos[2].map((a, i) =>
          edgeLine(a, neutralPos, weights.eN[i], `eN-${i}`, 540 + i * 20)
        )}

        {/* Output nodes — real logits (dimmed when NEUTRAL wins) */}
        {outputPos.map((p, i) => {
          const winner = !isNeutral && i === prediction;
          const isPositive = labels[i] === "POSITIVE";
          const fill = winner
            ? isPositive
              ? "#d1fae5"
              : "#fee2e2"
            : isNeutral
            ? "#f5f5f4"
            : "#ffffff";
          const stroke = winner
            ? isPositive
              ? "#059669"
              : "#dc2626"
            : "#94a3b8";
          const opacity = isNeutral ? 0.45 : 1;
          return (
            <g
              key={`out-${i}`}
              className="nn-node"
              opacity={opacity}
              style={{ animationDelay: `${550 + i * 80}ms` }}
            >
              <circle
                cx={p.x}
                cy={p.y}
                r={winner ? 18 : 14}
                fill={fill}
                stroke={stroke}
                strokeWidth={winner ? 3 : 2}
              />
              <text
                x={p.x}
                y={p.y + 4}
                textAnchor="middle"
                className={`text-[10px] font-bold ${
                  winner ? (isPositive ? "fill-emerald-700" : "fill-rose-700") : "fill-stone-500"
                }`}
              >
                {labels[i].slice(0, 3)}
              </text>
              <text
                x={p.x + 30}
                y={p.y - 2}
                className="text-[12px] fill-stone-800 font-mono"
              >
                {labels[i]}
              </text>
              <text
                x={p.x + 30}
                y={p.y + 12}
                className="text-[11px] fill-stone-500 font-mono"
              >
                logit = {adjLogits[i].toFixed(2)} → {(probs[i] * 100).toFixed(1)}%
              </text>
            </g>
          );
        })}

        {/* Virtual NEUTRAL output — wins when isNeutral */}
        <g
          className="nn-node"
          style={{ animationDelay: `${700}ms` }}
          opacity={isNeutral ? 1 : 0.55}
        >
          <circle
            cx={neutralPos.x}
            cy={neutralPos.y}
            r={isNeutral ? 16 : 11}
            fill={isNeutral ? "#fef3c7" : "#f5f5f4"}
            stroke={isNeutral ? "#d97706" : "#a8a29e"}
            strokeWidth={isNeutral ? 3 : 1.5}
            strokeDasharray={isNeutral ? "0" : "3 3"}
          />
          <text
            x={neutralPos.x}
            y={neutralPos.y + 4}
            textAnchor="middle"
            className={`text-[10px] font-bold ${
              isNeutral ? "fill-amber-700" : "fill-stone-500"
            }`}
          >
            ?
          </text>
          <text
            x={neutralPos.x + 30}
            y={neutralPos.y - 2}
            className={`text-[12px] font-mono ${
              isNeutral ? "fill-amber-800 font-semibold" : "fill-stone-500"
            }`}
          >
            NEUTRAL
          </text>
          <text
            x={neutralPos.x + 30}
            y={neutralPos.y + 12}
            className="text-[10px] fill-stone-500 font-mono italic"
          >
            {isNeutral ? "gap below δ" : "virtual class (off)"}
          </text>
        </g>

        {/* Travelling pulse along the path to the winner */}
        {(() => {
          const argmax = (arr) =>
            arr.reduce((bi, v, i, a) => (v > a[bi] ? i : bi), 0);
          const h1 = argmax(weights.e1[0]);
          const h2 = argmax(weights.e2[h1]);
          const h3 = argmax(weights.e3[h2]);
          const target = isNeutral ? neutralPos : outputPos[prediction];
          const pulse = [
            inputPos[0],
            hiddenPos[0][h1],
            hiddenPos[1][h2],
            hiddenPos[2][h3],
            target,
          ];
          const d = `M ${pulse.map((p) => `${p.x} ${p.y}`).join(" L ")}`;
          return (
            <>
              <path
                d={d}
                fill="none"
                stroke={isNeutral ? "#d97706" : "#f97316"}
                strokeOpacity={0.25}
                strokeWidth={3}
                strokeLinecap="round"
              />
              <circle
                r={6}
                fill={isNeutral ? "#d97706" : "#f97316"}
                style={{
                  offsetPath: `path("${d}")`,
                  WebkitOffsetPath: `path("${d}")`,
                  animation: "nnPulse 1600ms ease-in-out 600ms both",
                }}
              />
            </>
          );
        })()}
      </svg>
    </div>
  );
}

function SoftmaxBreakdown({ result, animKey }) {
  const { adjLogits, rawLogits, probs, exps, sumExps, labels, prediction, isNeutral } = result;
  const maxLogit = Math.max(...adjLogits);

  return (
    <div className="bg-white rounded-2xl border-2 border-stone-200 p-4">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-[10px] uppercase tracking-wider text-stone-500">
            <th className="text-left font-semibold pb-2">class</th>
            <th className="text-right font-semibold pb-2">
              1. logit (after dials)
            </th>
            <th className="text-right font-semibold pb-2">
              2. exp(logit − max)
            </th>
            <th className="text-right font-semibold pb-2">
              3. ÷ sum = probability
            </th>
          </tr>
        </thead>
        <tbody>
          {labels.map((label, i) => {
            const winner = !isNeutral && i === prediction;
            const pct = probs[i] * 100;
            const rawDiffers =
              rawLogits && Math.abs(adjLogits[i] - rawLogits[i]) > 0.001;
            return (
              <tr
                key={i}
                className={`border-t border-stone-100 ${
                  winner ? "bg-amber-50" : ""
                }`}
              >
                <td className="py-2 font-semibold">
                  <span
                    className={
                      label === "POSITIVE"
                        ? "text-emerald-700"
                        : "text-rose-700"
                    }
                  >
                    {label}
                  </span>
                  {winner && (
                    <span className="ml-2 text-[10px] font-mono px-1.5 py-0.5 rounded-full bg-amber-200 text-amber-900">
                      ← chosen
                    </span>
                  )}
                </td>
                <td className="py-2 text-right font-mono text-stone-700">
                  {adjLogits[i].toFixed(3)}
                  {rawDiffers && (
                    <div className="text-[10px] text-stone-400 italic">
                      raw {rawLogits[i].toFixed(2)}
                    </div>
                  )}
                </td>
                <td className="py-2 text-right font-mono text-stone-700">
                  {exps[i].toFixed(3)}
                </td>
                <td className="py-2 text-right font-mono">
                  <div className="inline-flex items-center gap-2">
                    <div className="w-32 h-3 bg-stone-100 rounded-full overflow-hidden">
                      <div
                        key={`${animKey}-${i}`}
                        className={`h-full ${
                          winner
                            ? "bg-gradient-to-r from-amber-300 to-accent"
                            : "bg-stone-300"
                        }`}
                        style={{
                          width: `${pct}%`,
                          transition: "width 700ms ease-out",
                        }}
                      />
                    </div>
                    <span className="w-14 text-right text-stone-800">
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                </td>
              </tr>
            );
          })}
          {isNeutral && (
            <tr className="border-t border-stone-100 bg-amber-50">
              <td className="py-2 font-semibold">
                <span className="text-amber-700">NEUTRAL</span>
                <span className="ml-2 text-[10px] font-mono px-1.5 py-0.5 rounded-full bg-amber-200 text-amber-900">
                  ← chosen (gap too small)
                </span>
              </td>
              <td colSpan={3} className="py-2 text-right text-xs italic text-stone-600">
                virtual class, triggered by neutral-zone (δ) dial
              </td>
            </tr>
          )}
        </tbody>
      </table>
      <div className="mt-3 pt-3 border-t border-stone-100 text-xs text-stone-600 leading-relaxed">
        <div>
          <span className="font-semibold text-stone-800">Step 1:</span> The
          final layer outputs one logit per class. Your dials reshape these:
          temperature divides every logit, positive bias adds a constant to
          POSITIVE. The numbers in the table reflect those edits.
        </div>
        <div className="mt-1">
          <span className="font-semibold text-stone-800">Step 2:</span> We
          subtract the max logit ({maxLogit.toFixed(2)}) before exp() so we
          don't overflow, then exponentiate to make every value positive.
        </div>
        <div className="mt-1">
          <span className="font-semibold text-stone-800">Step 3:</span> Divide
          each by the sum ({sumExps.toFixed(3)}). Result: numbers that add to
          1.0. The largest would normally be the model's answer.
        </div>
        <div className="mt-1">
          <span className="font-semibold text-stone-800">Step 4 (your dial):</span>{" "}
          If the gap between the top two probabilities is smaller than δ
          (neutral zone), we override the pick and say NEUTRAL instead.
          {isNeutral
            ? " That's what just happened."
            : " That didn't trigger this time."}
        </div>
      </div>
    </div>
  );
}
