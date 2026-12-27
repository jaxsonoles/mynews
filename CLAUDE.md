# MyNews

Single-user news intelligence app: ingests AI/tech and world news 24/7, ranks it
for its one reader, and turns it into project-opportunity theses.

Python 3.13 (pinned), `uv`, FastAPI, SQLite. Runs on a home server as systemd **user**
units, reached over Tailscale only.

---

## Hard rules

### 1. The brain is the `claude` CLI. Never an API key.

Spawn `claude -p`; never call a model
endpoint over HTTP, never read `ANTHROPIC_API_KEY`, never pass `--bare` (it
disables subscription OAuth).

The lean invocation, measured in `spikes/llm_probe.py`:

```
claude -p <prompt> --model haiku --output-format json --json-schema <schema>
  --system-prompt <text> --tools "" --no-session-persistence
  --disable-slash-commands --strict-mcp-config --mcp-config '{"mcpServers":{}}'
  --setting-sources project
```

Run it with `stdin=DEVNULL` (otherwise the CLI waits 3 s for stdin) and from an
empty working directory (so this file is not loaded into every call).

### 2. Every model call goes through the budgeted queue

One queue, one ledger of calls and tokens, a hard daily cap, priority tiers, and a
breaker that pauses the queue when a rate-limit or login message appears. Every
planner asks `brain.may_plan` first (its own gap and daily cap, and never while one
of its jobs is waiting), and a call is counted before it is made. The
pipeline shares the owner's interactive Claude limits — a runaway loop here locks them
out of their own tools. No module spawns `claude` directly.

### 3. Nothing the user sees may require the model

Recent, clustering, the impact prior and embedding relevance run locally. With the
queue paused or the CLI logged out, the app must still show a current, ranked
feed — just without summaries.

### 4. Model output and fetched content are untrusted input

Parsers survive prose instead of JSON, fences, nulls, invented enum values and
made-up dates without raising; each malformed case has a test. Check `is_error`
and the result text, not only the exit code.

Article text, feed fields and search results are written by strangers. Prompts say
so and treat them as data. Fetched content never selects an action directly.

### 5. Fetchers are polite

Honest `User-Agent`, conditional GET, per-host serialisation with jitter (Google
News returns 429 to concurrent requests), a whole-request deadline and a body cap.
One failing source never stops a run.

Article text is fetched only for the reader's own reading in the app (`reader.py`): what
the publisher serves to anyone, with no login or paywall workaround; a teaser is
shown as partial, never padded out. The text is cached for a month (longer only
for saved stories), stays on the tailnet, and is never republished or sent to the
model. It is stored as plain text blocks, so nothing fetched can run in the app.

### 6. Never claim an idea is novel

Idea output is a crowdedness class with a visible search log and named nearest
neighbours. Zero hits is "not found in N queries", never "nobody has built this".
Every rubric score cites evidence or is "unknown".

Enforced in code, not only in prompts: crowdedness is computed by rule from labelled
search hits, the judge can label only results the search returned, and neglectedness
is derived from the class. Do not let the model supply any of these directly.

### 7. Timestamps are UTC in the database, local at the edges

---

## Layout

| Path | What lives there |
|---|---|
| `mynews/config.py` | env → `Config`. Nothing else reads settings from `os.environ` (`brain` only passes it to the CLI, minus any API key). |
| `mynews/tuning.py` | every threshold and weight, with what it was calibrated on |
| `mynews/db.py` | schema as an append-only `MIGRATIONS` list |
| `mynews/text.py` | URL canonicalisation, title normalisation (pure) |
| `mynews/cluster.py` | average-linkage story clustering (pure, plus one in-memory index) |
| `mynews/merge.py` | model-judged merges of borderline story pairs; the lossless merge |
| `mynews/brain.py` | the only module that spawns `claude`: call, queue, ledger, sanitisers |
| `mynews/trust.py` | outlet trust tiers |
| `mynews/profile.py` | the editable profile and its seed |
| `mynews/rank.py`, `ranker.py` | scoring maths (pure) and the pass over the database |
| `mynews/triage.py` | model triage of the shortlist; mute confirmation |
| `mynews/explain.py` | concept cards: Wikipedia summary and video search link |
| `mynews/reader.py` | in-app reading: extract an article to plain blocks, pick the best outlet, cache it |
| `mynews/ideas.py` | idea generation (four lenses, two a day), the sceptical judge, crowdedness, lifecycle, brief |
| `mynews/learn.py` | the daily brief (one strong call); concept ratings (fast model) and the learned shelf; the counted Learn views: concepts hardest first, signal trends, news matching your open problems |
| `mynews/notify.py` | notifications: what is worth telling (no model), the schedule, Web Push to the phone |
| `mynews/novelty.py` | prior-art searches for an idea, with a log of every query |
| `mynews/sources.py` | `sources.yaml` loader and one parser per source shape |
| `mynews/fetch.py` | polite HTTP and the backoff schedule |
| `mynews/ingest.py` | raw items → items and stories |
| `mynews/worker.py` | the polling loop |
| `mynews/api.py` | FastAPI: reads the database only, serves `frontend/dist` |
| `frontend/` | Vite + React + shadcn/ui (scaffolded with the shadcn CLI), PWA |
| `spikes/` | rerunnable measurements; `calibrate_cluster.py` sets the clustering thresholds from labelled real headlines |
| `deploy/` | systemd user units |

## Conventions

- Migrations are an append-only list; never edit one that has shipped.
- Thresholds and weights live in `mynews/tuning.py` with the date and data they
  were calibrated on. The clustering threshold is specific to the embedding model
  and to average linkage; change either and rerun `spikes/calibrate_cluster.py`.
- A new model job is a handler with `build` and `apply`, registered in
  `worker.HANDLERS` and planned by a function with its own gap and daily cap.
  `apply` must survive any dict; add it to the arbitrary-output tests.
- SQLite has one write lock and the app writes through its own connection. The worker
  never ends a step inside a transaction and never waits on the network or the model
  inside one: write, commit, then await. `worker.maintain` commits after every step as
  a backstop, and `tests/test_worker.py` holds both rules.
- The model never hides, merges or rewrites on similarity alone where a wrong call
  is costly: similarity nominates, the model confirms (mutes, borderline merges).
- A source whose items are each their own story (papers, launches, releases) is
  `cluster: exact` in `sources.yaml`. Do not let those merge by similarity.
- Tests state properties (Hypothesis) wherever a law exists: idempotence,
  invariance, monotonicity, conservation, round trips. A new pure function gets
  its law; a new parser is added to the "cannot raise" tests automatically via
  `PARSERS`. When a test would pass against a broken implementation, it is not
  done: plant the bug and check.
- UI components come from the shadcn CLI (`npx shadcn@latest add <name>`), not
  hand-written equivalents. The look is **Paper**: the
  tokens in `frontend/src/index.css`, small capitals through the `kicker` utility and the
  `text` button, thin rules, square corners, one rust accent. Style through those, not
  with one-off colours.
- Two layouts, split at Tailwind's `lg` (1024 px). Below it is the phone: one column, and
  desktop work must not change a pixel of it. From `lg` up the app fills the window: lists
  use the `broadsheet` utility (ruled columns, as many as fit), running text keeps a
  readable measure, and what is left over goes to a side column.
- The phone often has no route to the server (Tailscale off). The service worker is
  network first and only falls back to saved copies; never precache `index.html`. Every
  request goes through `send` in `lib/http.ts`, which feeds the connection notice. Test a
  change to either by stopping **and** freezing (`kill -STOP`) a copy of the API: a hang
  behaves differently from a refusal.
- Text the model wrote to be read goes through `brain.as_prose`, which never cuts inside
  a word; `as_str` is for names and ids.
- Settings and secrets come from the environment; `mynews/config.py` lists every key.
- `profile.seed.yaml` is the first-run seed only. After that the profile lives in
  the database and is edited in the app; the model proposes changes as diffs and
  never rewrites it silently.

## Running

The app is live from this checkout as the user units `mynews-api` (port 8940) and
`mynews-worker`, exposed with `tailscale serve --https=8444`.

```sh
systemctl --user restart mynews-api mynews-worker   # after backend changes; see the note below
(cd frontend && npm run build)                      # after frontend changes; no restart
~/.local/bin/uv run python -m mynews doctor         # counts and source health
journalctl --user -u mynews-worker -f
```

Restarting `mynews-worker` kills a model call in flight, and that call is still counted
against the day's budget. Check first that `llm_jobs` has no row with status `running`
(the idea review can run for several minutes). `mynews-api` can be restarted at any time.

## Checks before you call it done

```sh
~/.local/bin/uv run pytest -q                       # ~35 s; no network, no model calls
HYPOTHESIS_PROFILE=thorough ~/.local/bin/uv run pytest -q   # 2,000 examples per property
(cd frontend && npm run lint && npm test && npm run build)   # the build is live at once
~/.local/bin/uv run python spikes/check_sources.py  # live: every source in sources.yaml
```
