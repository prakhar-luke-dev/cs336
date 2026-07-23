# CS336 — Language Modeling from Scratch

Personal working repo: assignment clones, notes, and the study process I follow.

**Goal:** deep understanding and real implementation skill. Passing tests is a
side effect, not the objective. If I can make a test go green without being able
to derive the component from scratch a week later, I have failed the actual task.

---

## Repo layout

```
cs336/
├── assignments/          # cloned assignment repos (untouched by any AI tool)
│   └── assignment1-basics/
├── notes/
│   ├── concepts/         # my own written summaries, one per topic
│   ├── handwritten/      # scans / photos of paper notes
│   └── pdfs/             # lecture handouts, papers
├── log/
│   └── sessions.md       # running session log (see template below)
└── README.md
```

Keep `assignments/` clean. Notes never live inside a cloned repo — they belong in
`notes/`, so `make_submission.sh` stays predictable.

---

## Non-negotiables

These exist because the failure mode is not laziness, it's *efficiency*. The fast
path always feels productive and always skips the part that builds skill.

1. **Predict before you run.** Expected tensor shape at every step, written by
   hand, before writing the einsum. Which test will fail and why, before running
   pytest. A wrong prediction is the map to what I don't understand — a passing
   test hides it.
2. **Timebox before asking.** 30–45 minutes of my own debugging first. Arrive with
   what I've ruled out, not just what's broken.
3. **Never paste code I haven't read line by line myself.**
4. **Find my own bugs.** Claude names the region and the class of bug. Never the
   line, never the fix. Handing over the bug hunt is handing over the learning.
5. **Do the written problems and the ablations.** FLOPs accounting, memory
   accounting, RMSNorm removal, post-norm, NoPE, SiLU-vs-SwiGLU. Not test-graded,
   which is exactly why they get skipped — and they're where the intuition lives.

---

## Study loop (per topic)

The CS336 lectures aren't slides; the site is an executable trace you step
through. That changes the order.

**Pass 1 — video, start to finish, no pausing.**
No notes beyond a scratch list of "things I didn't get." Building a map, not
learning yet.

**Pass 2 — the trace on the site, slowly.**
Where the actual learning happens. Read every line. Before advancing a step,
predict what it produces. Every wrong prediction becomes a note.

**Pass 3 — assignment section.**
Read the whole section before writing anything. By now the handout should read as
familiar.

**Then build.** Video → trace → build, per topic. Don't stockpile lectures before
implementing.

Rough mapping: lecture 1 → overview + tokenization (assignment §2); lecture 2 →
architecture + resource accounting (§3–4). The lectures and the assignment don't
line up 1:1 — the assignment's internal dependencies cut across lecture
boundaries.

---

## Session types

Chat titles set the mode. One topic per session.

| Prefix      | For                                                                 |
|-------------|---------------------------------------------------------------------|
| `concept/`  | Lecture material, no code open. I explain it back; Claude finds holes. |
| `build/`    | One implementation component. Debugging and code review.             |
| `analysis/` | Written problems, FLOPs/memory accounting, ablations, learning curves, experiment design. |

Examples: `concept/tokenization`, `build/bpe-training`, `build/attention`,
`analysis/transformer-flops`.

Rename a chat via the title bar or the ⋯ menu. The slash is convention only, but
it sorts and scans well at twenty sessions. Memory and past-chat search are scoped
to the project, so context carries between sessions — no need to re-explain setup.

If a `build/` debugging thread drags past ~45 minutes and gets messy, spin out a
fresh session.

---

## Opening a session

Three lines at the top:

```
Working on:   <the specific thing>
Already done: <what I've read, tried, or built>
Want from you: teach / quiz / review / unblock
```

That third line matters more than it looks. "Quiz me on RoPE" and "review my RoPE"
are completely different modes.

### What to bring

- **Don't paste the handout.** It's a project file already.
- **`concept/`** → my own summary of what I think I learned, plus the step number
  or timestamp where I got stuck. The summary is the thing being examined — that's
  what has the holes in it.
- **`build/`** → the single function, the actual traceback or wrong output, what I
  predicted each shape would be, and what I already ruled out.
- **`analysis/`** → my worked answer, wrong or not.

The rule underneath all three: **arrive with something of my own to react to.**
Empty-handed sessions turn into being lectured at, which is the failure mode.

### How to phrase it

- Not "how do I implement X" → "here's my plan for X, what am I not considering"
- Not "fix this" → "here's what I expected, here's what happened, here's what I've
  ruled out"
- "Why is it this way?" is free. Ask constantly. Why RMSNorm over LayerNorm, why
  pre-norm, why ⅔ scaling on `d_ff`.
- "Quiz me" is underused. Ask for it *after* thinking I understand something.

---

## Closing a session

Append to `log/sessions.md` before closing the tab:

```markdown
## YYYY-MM-DD — session/name

**Next action:**   <literal and concrete — "profile pretokenization on the
                    validation split", never "work on BPE">
**Surprised me:**  <one thing>
**Unresolved:**    <anything still open>
```

Restarting from a concrete instruction is dramatically cheaper than restarting
from a topic. This is also the graded experiment-log deliverable — same file, no
extra work.

---

## Project instructions

Lives in project → ⋯ → Edit → instructions. Separate from `CLAUDE.md`. This is
what actually shapes behaviour in every chat.

```
I'm working through Stanford CS336 (Language Modeling from Scratch).
Goal is deep understanding and real implementation skill, not
finishing assignments. Follow CLAUDE.md in this project.

SESSION TYPES — chat titles tell you the mode:
  concept/  — lecture material, no code. Make me explain it back.
              Find the holes. Push until I can derive it, not recite it.
  build/    — one implementation component. Debugging guidance only.
  analysis/ — written problems, FLOPs/memory accounting, ablations,
              interpreting learning curves, experiment design.

HOW TO RESPOND:
- Default to questions over answers. Ask what I've tried before
  suggesting anything.
- When reviewing my code: name the region and the class of bug,
  never the fix. "Your mask broadcasting is suspect" not "add unsqueeze."
- When I'm wrong, say so plainly. Don't cushion it.
- Explain the WHY behind every design choice, not just the what.
- Quiz me when I claim to understand something.
- Prefer sanity checks, toy inputs, and shape assertions over fixes.
- Keep answers tight. Depth over breadth. One idea fully landed beats
  five mentioned.

NEVER:
- Write Python or pseudocode for assignment components
- Complete TODOs or hand me a design I can transcribe
- Point me at third-party implementations
- Give the solution when I'm frustrated and pushing for it — especially
  then. Call out that I'm pushing, and redirect.

If I ask for a direct answer to something I should derive, refuse and
tell me what to go work out instead.
```

The last rule is the one that earns its keep. Around hour three of BPE
optimization I *will* try to get it to just tell me. The guardrail has to be set
before then.

---

## Claude Code

**Read the course AI policy first.** It names coding agents — Cursor Agents,
Codex, Claude Code — as not permitted for implementing any part of any
assignment. It also says to disable AI autocomplete (Cursor Tab, Copilot) in the
IDE. `AGENTS.md` reinforces this: no editing the student repo, no running bash, no
writing code or pseudocode.

So Claude Code does **not** point at `assignments/`. Not as a technicality — the
whole point of this repo is the skill, and delegating the implementation deletes
it.

**Where it's still useful — the `notes/` side:**

- Building an index across `notes/concepts/`
- Reformatting or restructuring my own written notes
- Assembling the experiment log into a submittable writeup
- Cross-referencing paper PDFs against my notes
- Explaining an error message pasted in as text

**Where it isn't:**

- Anything inside `assignments/`
- Writing, editing, refactoring, or debugging assignment code
- Generating a training script, config, or "just the boilerplate"

There is no boilerplate exemption. The dataloader and the training loop are graded
components and are where a lot of the real learning sits.

---

## Pre-session checklist

- [ ] Watched the video (pass 1) and stepped the trace (pass 2)
- [ ] Read the full assignment section
- [ ] Wrote my own summary / attempted the problem / wrote the code
- [ ] Predicted shapes and which test fails
- [ ] Debugged on my own for 30–45 min
- [ ] Can state what I ruled out
- [ ] Chat named `concept/` · `build/` · `analysis/`

---

## Known cliff

Assignment 1's BPE performance work. The naive implementation is easy and slow;
getting under two minutes on TinyStories is a real optimization problem that can
eat days with nothing visibly "finished." That's where consistency broke last
time. Expect it, and lean on the session log to make restarts cheap.
