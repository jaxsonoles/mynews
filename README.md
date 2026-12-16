<img src="assets/icon.svg" width="96" height="96" alt="MyNews logo: a letter M shaped like an open newspaper, with a rust dot above the fold">

# MyNews

A personal news tool with one job: turn what is happening in the world into ideas
for things worth building.

**Open it:** https://server.example.ts.net:8444 (on the tailnet only). On an
iPhone, use Share → Add to Home Screen to install it as an app.

**"Can't reach your server"** means Tailscale is off on that device: switch it on and
the page reconnects by itself. Until then you can read what was loaded last, including
articles you had opened. Turning on *VPN On Demand* in the Tailscale app avoids it.

## What you see

| Tab | What it is |
|---|---|
| **Top** | A written brief of the day's few themes, each linked to the stories it rests on, then about 20 stories chosen for you: how well a story fits your profile, how much it matters, and how fresh it is. A few slots are deliberately from outside your interests and say so. |
| **Recent** | Everything, newest first, updating live. Filter by AI, Labs, Analysis, Papers, Code, World or Signals. |
| **Ideas** | Project ideas generated from the day's stories, each checked against what already exists. Keep, park or kill them; download a one-page brief to start from. You can also type in an idea of your own and get the same search and review. |
| **Learn** | The concepts that keep coming up this week with a plain explanation, which kinds of change are gathering day by day, and the news that touches each open problem in your profile. |
| **Saved** | Stories you kept. |
| **Search** | Every story collected. |
| **Profile** | The lines of text that steer everything, the appearance (Paper, Night or match the device), how much of the day's model budget is used, the health of each source, and notifications (**Alerts**). |

Tap a headline to **read the story inside the app**, in the same layout whoever
published it: a short summary and why it matters, then the article text from the
most trusted outlet that serves it in full, with the other outlets one tap away.
Paywalled pages show only what is freely available.

On a story: **More** and **Less** teach the ranking, **Hide** removes it, **Videos** searches YouTube for
the headline, and **Details** shows who else reported it, plain explanations of the
concepts involved, and why you are seeing it.

**Notifications** come to the phone even when Tailscale is off: Profile → Alerts → Turn on
(on an iPhone, from the app installed on the Home Screen). They cover a big story a
dozen outlets are covering, a new story that closely matches one of your open problems,
today's idea, the daily brief, and MyNews itself needing you (the `claude` CLI logged
out, a source down for a day). At most six a day, held overnight, and whatever arrives
close together comes as one. Opening one needs the tailnet like the rest of the app.

## How it works

1. **Collect.** A worker polls about 60 sources every 5 to 60 minutes: Hacker News,
   arXiv, Hugging Face, AI lab blogs, tech press, the BBC, Guardian, NYT, NPR,
   Reuters and AP, plus launch and regulation feeds. The list is `sources.yaml`.
2. **Group.** Each headline is turned into a vector on this machine (no cloud call)
   and headlines about the same event are grouped into one story. It merges on its
   own only when very sure; borderline pairs are shown to the model, which decides.
3. **Weigh the source.** Every outlet has a trust tier (`mynews/trust.py`). Wire
   services and primary sources count most. The most trusted outlet's headline
   leads a story, and a story carried only by unknown outlets is labelled.
4. **Rank.** Stories are scored against your profile and by impact (trusted
   coverage, how fast it is spreading, discussion, and the model's read of its
   significance). Your votes train a small personal model once there are 20 of them.
5. **Read.** The fast Claude model reads the best-scoring stories in batches: a
   two-sentence summary, why it matters, concepts worth explaining, and which
   *opportunity signals* it carries (a new capability, a price collapse, a new
   rule, a shutdown, an emerging pain point, and so on).
6. **Generate ideas.** Twice a day the stronger model proposes projects through one
   of four lenses, two per day: *colliding* stories from different areas; standing
   in the shoes of specific ordinary people; following a story's consequences two
   steps out; and borrowing a mechanism from an unrelated field. It must hand back
   all its drafts rated for obviousness, and the app throws away any idea rated more
   obvious than the middle of them.
7. **Check them.** A separate, sceptical pass searches the web itself for existing
   versions, labels what it finds, and scores the idea on seven things. A score
   needs evidence it can point at (a story, a search result, a link) or it is
   capped. If the reviewer can name an existing alternative, the idea is never
   called open. At most three ideas a day are put in front of you.

The app never says an idea is new. It shows every search it ran and what it found.

## The model budget

All model work goes through the `claude` command on your own subscription, never an
API key. Those calls share your personal Claude limits, so there is a hard daily
cap (80 fast calls, 6 strong ones) and everything pauses by itself if Claude reports
a usage limit, then resumes. If the model is unavailable the app still collects,
groups and ranks; it just stops summarising and generating until it is back.

## Running it

It runs from this folder as two services and is published on the tailnet by
Tailscale.

```sh
systemctl --user status mynews-api mynews-worker    # are they up
systemctl --user restart mynews-api mynews-worker   # after changing Python code
(cd frontend && npm run build)                      # after changing the interface
journalctl --user -u mynews-worker -f               # watch it work
~/.local/bin/uv run python -m mynews doctor         # counts and source health
~/.local/bin/uv run pytest -q                       # tests: no network, no model calls
```

First-time setup on a new machine: `uv sync`, `(cd frontend && npm ci && npm run
build)`, copy `deploy/*.service` to `~/.config/systemd/user/`, enable them, then
`tailscale serve --bg --https=8444 http://127.0.0.1:8940`.

Data lives in `data/` (not in git): the SQLite database, the embedding model, and
`vapid.pem`, the key the push services know this server by. Keep that file: a new key
means every device has to turn notifications on again. Each push request names a contact
for the push service; set yours as `MYNEWS_PUSH_CONTACT=mailto:you@example.com` in
`~/.config/mynews/env` (the default is a placeholder).

## Where things are

- `mynews/` — the backend. `CLAUDE.md` lists each file and the rules it follows.
- `frontend/` — the web app (React, shadcn/ui).
- `sources.yaml` — what is polled. `profile.seed.yaml` — the starting profile.
- `docs/PLAN.md` — why it is built this way, including what was measured and what
  turned out wrong along the way.
- `tests/` — mostly properties checked with Hypothesis; `tests/fixtures/` holds real
  headlines used to pin the grouping thresholds.

## Known limits

- Ranking weights are starting values, not yet tuned on your use.
- Grouping was calibrated on one day of headlines labelled by a model, not by people.
- Video links are YouTube searches, not hand-picked videos.
- The daily brief is written once, mid-morning UTC, from the model's own summaries of
  the stories. It links every theme to its stories; read those before relying on it.
- "Your problems" matches by meaning with a cut-off measured on one day of news. Until
  you add open problems to your profile, that section is empty.
- The reader cannot open paywalled articles or Google News redirect links; it falls
  back to another outlet or the summary.
- The trust list is an editable starting point, not a verdict on any outlet.
- An idea of your own waits for the next review run. There are at most three a day, so
  on a busy day the verdict comes the next day. Its keywords are sent to Hacker News
  and GitHub search, and the reviewer searches the web.
- Notification limits and the twelve-outlet bar for a big story are starting values.
  A digest names at most four things; the rest are under Profile → Alerts.
- Idea scores are a first filter. The first step on any idea is the cheapest
  real-world test it suggests.
