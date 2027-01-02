<img src="assets/icon.svg" width="96" height="96" alt="MyNews logo: a letter M shaped like an open newspaper, with a rust dot above the fold">

# MyNews

A self-hosted news reader with one job: turn what is happening in the world into ideas
for things worth building.

A worker collects AI, tech and world news from about 60 public feeds, groups headlines
about the same event into one story, and ranks the stories against a short profile of
what you care about. Claude (through the `claude` CLI, under a hard daily budget)
summarises the best ones, writes a daily brief, and proposes project ideas that a
separate sceptical pass then checks against what already exists. The interface is an
installable web app (PWA) with push notifications.

It is built for one reader on one machine: there are no accounts, and the API is meant
to sit behind a private network such as Tailscale.

| Top (desktop) | Ideas (desktop) | Top (phone) |
|---|---|---|
| ![The Top tab on a desktop: the daily brief beside ranked stories](docs/screenshots/top-desktop.png) | ![The Ideas tab: a reviewed project idea with its fit score](docs/screenshots/ideas-desktop.png) | ![The Top tab on a phone](docs/screenshots/top-mobile.png) |

*Screenshots use real headlines from public feeds on the day they were taken. The
summaries, brief and ideas in them are demo data written for the screenshots, not model
output, and the profile is the generic example in `profile.seed.yaml`.*

## Features

| Tab | What it is |
|---|---|
| **Top** | A written brief of the day's few themes, each linked to the stories it rests on, then about 20 stories chosen by fit with your profile, how much they matter, and how fresh they are. A few slots are deliberately from outside your interests and say so. |
| **Recent** | Everything, newest first, updating live. Filter by AI, Labs, Analysis, Papers, Code, World or Signals. |
| **Ideas** | Project ideas generated from the day's stories, each checked against what already exists. Keep, park or kill them, or download a one-page brief. You can also enter an idea of your own and get the same search and review. |
| **Learn** | The concepts that keep coming up this week with a plain explanation, which kinds of change are gathering, and the news that touches each open problem in your profile. |
| **Saved**, **Search** | Stories you kept; full-text search over everything collected. |
| **Profile** | The lines of text that steer everything, the theme (Paper, Night or follow the device), how much of the day's model budget is used, the health of each source, and notification settings. |

- **In-app reader.** A story opens in one consistent layout: a short summary and why it
  matters, then the article text from the most trusted outlet that serves it in full.
  Paywalled pages show only what is freely available.
- **Feedback that trains the ranking.** *More* and *Less* on a story adjust the ranking;
  after 20 votes a small personal model is trained on them.
- **Push notifications** (Web Push, VAPID) for a story many outlets are covering, a new
  story that matches one of your open problems, today's idea, the daily brief, and the
  app itself needing attention. At most six a day, held overnight, grouped when several
  arrive together.
- **Works when the server is out of reach.** The service worker is network first and
  falls back to saved copies of what was last loaded, with a notice that says so.

## How it works

```
 RSS / Atom / JSON feeds ──► fetch ──► extract ──► embed ──► cluster ──► rank ──► API ──► PWA
 (sources.yaml)             polite     feedparser  fastembed  stories     profile   FastAPI  React
                            HTTP       trafilatura (local)    + merges    + impact  SQLite   + push
                                                                 │
                                         budgeted queue ──► claude -p (summaries, brief, ideas, review)
```

1. **Collect.** The worker polls each source in `sources.yaml` on its own interval (from
   every 10 minutes): Hacker News, arXiv, Hugging Face, AI lab blogs, GitHub releases,
   tech press, and world news from outlets such as the BBC, the Guardian, NPR and the
   wire services. Requests are polite: an honest User-Agent, conditional GET, one
   request at a time per host, deadlines and size caps. A failing source never stops a run.
2. **Group.** Each headline is embedded on the machine with
   [fastembed](https://github.com/qdrant/fastembed) (no cloud call) and headlines about
   the same event are clustered into one story by average linkage. The thresholds were
   calibrated on 967 real headlines (`tests/fixtures/`, `spikes/calibrate_cluster.py`).
   Clear matches merge automatically; borderline pairs are sent to the model to confirm.
3. **Weigh the source.** Each outlet has an editable trust tier (`mynews/trust.py`). The
   most trusted outlet's headline leads a story, and a story carried only by unknown
   outlets is labelled.
4. **Rank.** Stories are scored by similarity to your profile and by impact (trusted
   coverage, how fast it is spreading, discussion, and the model's read of significance).
5. **Summarise.** The fast model reads the best-scoring stories in batches: a
   two-sentence summary, why it matters, concepts worth explaining, and which
   *opportunity signals* it carries (a new capability, a cost collapse, a new rule, a
   shutdown, a pain point, and so on). Article text fetched for the reader is never sent
   to the model.
6. **Generate ideas.** Twice a day the strong model proposes projects through one of
   four lenses: colliding stories from different areas, specific ordinary people,
   consequences two steps out, and a mechanism borrowed from an unrelated field. It must
   return all its drafts rated for obviousness, and the code drops any idea rated more
   obvious than the median.
7. **Check them.** Each idea's search queries are run against Hacker News and GitHub,
   and a separate reviewer searches the web, labels what it finds, and scores the idea
   on seven dimensions. A score without evidence it can point to is capped. How crowded
   an idea is gets computed by rule from the labelled results, not taken from the model,
   and the app never calls an idea new: it shows every search it ran. At most three
   ideas a day are put forward.

### The model budget

All model work goes through one queue (`mynews/brain.py`) that spawns the `claude` CLI on
the owner's own subscription; no API key is read or used. A ledger counts every call
before it is made, with a hard daily cap (86 fast calls, 6 strong ones) and per-job caps
under it. If the CLI reports a usage limit or a login problem, the queue pauses itself and
resumes later. Nothing the reader sees depends on the model: with the queue paused the app
still collects, groups and ranks, just without summaries and ideas.

### Stack

- **Backend:** Python 3.13, FastAPI, SQLite (WAL, FTS5, append-only migrations), uvicorn,
  fastembed, feedparser, trafilatura, httpx, py-vapid / http-ece for Web Push.
- **Frontend:** React 19, Vite, TypeScript, Tailwind CSS 4, shadcn/ui, TanStack Query,
  vite-plugin-pwa.
- **Deployment:** two systemd user units (`deploy/`), API on `127.0.0.1:8940`, published
  on a private network with `tailscale serve`.

## Setup

Needs Python 3.13 with [uv](https://docs.astral.sh/uv/), Node.js, and for the model
features the [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI logged in
on the same machine. Without it the app still runs as a ranked, grouped news reader.

Edit `profile.seed.yaml` to describe your own interests first, then:

```sh
uv sync
(cd frontend && npm ci && npm run build)

uv run python -m mynews once      # poll every source once (downloads the embedding model)
uv run python -m mynews worker    # keep polling, ranking and running model jobs
uv run python -m mynews api       # serve the API and the built app on 127.0.0.1:8940
uv run python -m mynews doctor    # counts and source health
```

`profile.seed.yaml` is read once, on the worker's first start, into the database; after
that the profile is edited in the app. Settings come from environment variables read in
`mynews/config.py`: `MYNEWS_DATA` (default `data/`), `MYNEWS_PORT`, `MYNEWS_HOST`,
`MYNEWS_PUSH_CONTACT` (a `mailto:` address the push services can reach you at),
`MYNEWS_ALLOWED_HOSTS` (host names the app answers to besides `localhost`, IP addresses,
bare and `.local` names and `*.ts.net`; needed only behind your own domain), and
`MYNEWS_USER_AGENT`. Set the last one to include a contact URL, for example
`MyNews/0.1 (https://your-site.example; feed reader)`: Wikipedia, which the Learn tab
uses for explanations, refuses the default value with HTTP 403. The systemd units read these from
`~/.config/mynews/env`.

To run it as a service, copy `deploy/*.service` to `~/.config/systemd/user/`, set
`WorkingDirectory` to your checkout, enable both units, and publish the API privately,
for example `tailscale serve --bg --https=8444 http://127.0.0.1:8940`, then open
`https://your-server.example:8444`. On an iPhone, Share → Add to Home Screen installs it
as an app, which is also where notifications are turned on.

Everything the app keeps lives in `data/` (gitignored): the SQLite database, the embedding
model, and `vapid.pem`, the push key pair generated on first use. Keep that file: a new key
means every device has to turn notifications on again.

## Tests

```sh
uv run pytest -q                                   # backend: no network, no model calls
HYPOTHESIS_PROFILE=thorough uv run pytest -q       # more examples per property
(cd frontend && npm run lint && npm test)          # frontend (Vitest)
uv run python spikes/check_sources.py              # live check of every source (uses the network)
```

The backend suite (about 550 tests) is mostly properties checked with
[Hypothesis](https://hypothesis.readthedocs.io/): idempotence, invariance and round trips
for the pure functions, and "cannot raise" tests that feed every model-output parser
prose, broken JSON, nulls and invented values. `tests/fixtures/` holds real headlines used
to pin the clustering thresholds. `spikes/` holds the rerunnable measurements behind the
tuning values in `mynews/tuning.py`.

## Known limits

- Ranking weights are starting values, not yet tuned on real use.
- Clustering was calibrated on one day of headlines labelled by a model, not by people.
- Video links are YouTube searches, not hand-picked videos.
- The daily brief is written once a day from the model's own summaries; every theme
  links to its stories, which are the thing to read before relying on it.
- The reader cannot open paywalled articles or Google News redirect links; it falls back
  to another outlet or the summary.
- The trust list is an editable starting point, not a verdict on any outlet.
- Idea scores are a first filter. The first step on any idea is the cheapest real-world
  test it suggests.

## How it was built

MyNews was built with AI pair programming: most commits were written together with
Claude through Claude Code (they carry `Co-Authored-By: Claude` trailers), steered by the
rules in [`CLAUDE.md`](CLAUDE.md), which also documents each module and the conventions
the code follows.
