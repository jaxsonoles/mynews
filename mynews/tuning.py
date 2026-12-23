"""Every threshold and weight, with what it was calibrated on.

The clustering numbers are specific to the embedding model: change EMBED_MODEL and
they must be recalibrated with spikes/calibrate_cluster.py.
"""
import math

EMBED_MODEL = "ibm-granite/granite-embedding-small-english-r2"
EMBED_DIM = 384

# Story clustering: average linkage with a Gaussian time kernel.
# Calibrated 2026-12-15 with spikes/calibrate_cluster.py on 967 real headlines and
# 791 model-labelled pairs (tests/fixtures/headlines.*); docs/PLAN.md §12c has the
# table. Headline embeddings cannot give precision and recall at once, so merging
# is split in two:
#   score >= CLUSTER_JOIN            join now (measured pair precision 0.95)
#   CLUSTER_REVIEW <= score < JOIN   stay separate, and ask the model whether to merge
CLUSTER_JOIN = 0.91
# One outlet rarely writes two separate articles about the same event, so joining a
# story that already has an item from the same source needs a higher score.
CLUSTER_SAME_SOURCE_JOIN = 0.93
CLUSTER_REVIEW = 0.86
CLUSTER_SIGMA_HOURS = 72.0   # width of the Gaussian time kernel
# Past this gap even an identical headline cannot reach CLUSTER_REVIEW, so older
# stories are not loaded as candidates at all. Derived, not tuned.
CLUSTER_ACTIVE_HOURS = CLUSTER_SIGMA_HOURS * (-2.0 * math.log(CLUSTER_REVIEW)) ** 0.5
MERGE_BATCH = 40             # pairs per model call
MERGE_MIN_PENDING = 8        # ...or anything older than MERGE_MAX_WAIT_MINUTES
MERGE_MAX_WAIT_MINUTES = 45
MERGE_MIN_GAP_MINUTES = 15
MERGE_DAILY_CAP = 16

# Exact-match windows.
URL_MATCH_DAYS = 14        # same canonical URL joins the same story within this
TITLE_KEY_MIN_TOKENS = 4   # shorter titles ("Update") are too generic to match on

# Ingestion.
MAX_ITEM_AGE_DAYS = 7      # feeds that publish their whole archive are cut here
SUMMARY_MAX_CHARS = 1000
RESOLVE_TITLES_PER_RUN = 5
MAX_NEW_ITEMS_PER_RUN = 150   # per source per poll; the rest arrive on later polls
VECTOR_RETENTION_DAYS = 30    # item vectors older than this are dropped nightly

# Fetching.
FETCH_CONCURRENCY = 6
HOST_JITTER_SECONDS = (0.3, 1.5)
FETCH_DEADLINE_SECONDS = 45.0  # whole request, including a slow body
FETCH_MAX_BYTES = 8_000_000
FETCH_MAX_REDIRECTS = 5
BACKOFF_CAP_MINUTES = 24 * 60
WORKER_TICK_SECONDS = 30

# Model budget. These calls share the owner's interactive Claude limits, so the
# caps are deliberately low; raise them only from the ledger in `llm_jobs`.
LLM_FAST = "haiku"
# Opus since 2026-12-16 (Sonnet before): ideas, their review, the brief and the profile review.
# The full id since 2026-12-23, not the `opus` alias: the CLI (2.1.348) still resolved the alias
# to claude-opus-5-5 a day after 5.6 was out. Move this by hand when the next one lands.
LLM_STRONG = "claude-opus-5-6"
# Used when a model is busy (by the CLI, within the call) or refused for a usage limit (by
# brain.run_next, on the next attempt). The call still counts against the queued model's cap.
LLM_FALLBACK = {LLM_STRONG: "sonnet"}
# Strong: the kinds' own caps add up to 7 (2 idea runs, up to 3 judgings, 1 brief, 1 profile
# review), one more than this. This shared cap is the one that holds: the last job waits a day.
# Fast: the kinds' own caps add up to exactly this (triage 50, merges 16, mute checks 6, obvious
# checks 6, baselines 2, concept ratings 6), so none of them can take another's calls. Raised
# 80 -> 86 on 2026-12-16 for the concept ratings, about 12k tokens each.
LLM_DAILY_CAP = {LLM_FAST: 86, LLM_STRONG: 6}
LLM_PAUSE_HOURS_LIMIT = 3.0   # after a usage-limit message
LLM_PAUSE_HOURS_AUTH = 12.0   # after a login problem: needs a human

# Ranking. Starting values from docs/PLAN.md §6; none are calibrated yet.
RANK_WINDOW_HOURS = 72.0          # stories scored for Top
RANK_MIN_GAP_SECONDS = 60         # after new items arrive
RANK_MAX_GAP_SECONDS = 300        # with nothing new: time decay alone moves scores slowly
IMPACT_WEIGHTS = {"coverage": 0.35, "velocity": 0.20, "social": 0.20, "significance": 0.25}
IMPACT_COVERAGE_FULL = 8          # outlets at which coverage saturates
IMPACT_SOCIAL_FULL = 1000         # points at which social saturates
IMPACT_VELOCITY_FULL = 5          # items in the last 6 hours at which velocity saturates
IMPACT_OVERRIDE = 0.9             # this much impact shows a story even if muted
TOP_RELEVANCE_EXP = 0.6
TOP_IMPACT_EXP = 0.4
HALF_LIFE_HOURS = {"world": 16.0, "ai": 30.0, "labs": 30.0, "analysis": 30.0, "code": 30.0,
                   "ideas": 48.0, "papers": 96.0}
MUTE_Z = 2.0                      # a mute line must match this many std devs above its mean
                                  # to make a story a *suspect*; only the model hides it
MUTE_CHECK_BATCH = 80
MUTE_CHECK_MIN_PENDING = 10
MUTE_CHECK_MAX_WAIT_MINUTES = 60
MUTE_CHECK_MIN_GAP_MINUTES = 30
MUTE_CHECK_DAILY_CAP = 6
ANTI_PENALTY = 0.5
TOP_SLOTS = 20
TOP_WORLD_SHARE = 0.4             # of the exploit slots; the rest go to AI and tech lanes
TOP_EXPLORE = {"adjacent": 3, "outside": 2, "wildcard": 1}
TOP_PER_LANE_CAP = 6
MMR_LAMBDA = 0.7
ADJACENT_BAND = (0.40, 0.70)      # relevance percentile
OUTSIDE_BELOW = 0.40
# The big stories: what is most widely covered, whoever it is for. Set 2026-12-16 by reading
# the threads these make on five days of live headlines (2,188 stories): at 0.87 the nine
# GPT-6.3 Astra stories join and none of the AstraZeneca ones do; at 0.85 long headlines
# that merely share a rare word began to join. Rerun spikes/big_stories.py to check.
# Not calibrated on labels.
BIG_POOL_DAYS = 7                 # coverage this old still counts toward a thread
BIG_LINK_COS = 0.87               # headline similarity needed, on top of a shared rare name
BIG_NAME_CAPS = 0.8               # a word capitalised this often mid-headline is a name
BIG_NAME_MAX_SHARE = 0.01         # a name in more than this share of the week's stories
BIG_NAME_MIN_DF = 5               # (and at least this many) links nothing: Google, Trump
BIG_HALF_LIFE_HOURS = 72.0        # an outlet's weight halves this long after it last covered it
BIG_SLOTS = {"tech": 4, "world": 2}
BIG_THREAD_SHOWN = 6              # related stories listed under a big story
CLASSIFIER_MIN_LABELS = 20        # with at least 5 of each class
CLASSIFIER_BLEND = 0.5
CLASSIFIER_L2 = 1.0

# Triage and explainers.
TRIAGE_BATCH = 20
TRIAGE_MIN_GAP_MINUTES = 20
TRIAGE_DAILY_CAP = 50
TRIAGE_WINDOW_HOURS = 36
CONCEPTS_PER_TICK = 4
TRIAGE_CONCEPTS = 4               # concepts named per story (3 until 2026-12-16)
# Rating how hard each concept is, and whether its Wikipedia hit fits (learn.Rate). Only the
# week's unrated concepts are sent; uncalibrated starting values.
CONCEPT_RATE_BATCH = 80
CONCEPT_RATE_GAP_MINUTES = 45
CONCEPT_RATE_DAILY_CAP = 6
CONCEPT_RATE_MIN_PENDING = 10     # fewer than this wait, unless the oldest has waited this long:
CONCEPT_RATE_MAX_WAIT_HOURS = 3

# Ideas. Uncalibrated starting values.
IDEA_STORY_WINDOW_HOURS = 60      # how far back generation looks for signals
IDEA_MIN_SIGNAL_STORIES = 12      # do not generate from a thin day
IDEA_STORIES_PER_CALL = 28
IDEAS_PER_CALL = 6
IDEA_LENS_GAP_HOURS = 5           # between two generation calls
IDEA_DUPLICATE_COS = 0.87         # an idea this close to an existing one is dropped. Measured
                                  # 2026-12-15 on the first six live ideas: rewordings scored
                                  # 0.91-0.92, the closest pair of distinct ideas 0.81.
IDEA_SPARKS_PER_DAY = 3
IDEA_VALIDATING_LIMIT = 3
IDEA_JUDGE_BATCH = 6
IDEA_JUDGE_GAP_MINUTES = 20
IDEA_JUDGE_DAILY_CAP = 3
IDEA_OBVIOUS_COS = 0.87           # an idea worded almost like a baseline idea is dropped outright.
                                  # Measured 2026-12-15: with this embedding model same-topic and
                                  # unrelated ideas overlap at 0.80-0.83, so cosine only catches
                                  # near-paraphrases (one of six). The real test is the model
                                  # check in ideas.ObviousCheck.
IDEA_BASELINE_DAYS = 3            # baselines from this many days are compared against
IDEA_MIN_FIT_TO_SURFACE = 2.5     # below this an idea is listed but never put forward
IDEA_JUDGE_OBVIOUS_MAX = 70       # the reviewer rating an idea above this keeps it off the shortlist
IDEA_MIN_DRAFTS = 8                # with fewer drafts the "discard the obvious half" rule cannot be checked
IDEA_CANDIDATES_MAX = 36
IDEA_OWN_WAITING = 5              # the reader's own ideas that may wait for a review at once

# Reader.
READER_PREFETCH_PER_TICK = 2      # articles fetched ahead per worker pass, for stories on Top
ARTICLE_RETENTION_DAYS = 30       # cached article text is dropped after this, unless saved
READ_SECONDS_FOR_INTEREST = 30    # reading this long counts as mild interest
READER_FETCH_SECONDS = 15         # per outlet
READER_TOTAL_SECONDS = 25         # for opening one story, across outlets
READER_MAX_HTML_BYTES = 3_000_000 # a larger page is not parsed at all
READER_MAX_TAGS = 60_000          # '<' characters; an article page has a few thousand

# Daily brief and the Learn page.
BRIEF_MIN_STORIES = 25            # triaged stories from the last day needed to write one
BRIEF_STORIES = 40                # how many are given to the model
BRIEF_THEMES = 6
BRIEF_AFTER_HOUR_UTC = 10         # written once the overnight news is in: early morning in the
                                  # Americas. A guess at the reader's day, not a measurement.
LEARN_DAYS = 7                    # concepts and trends look this far back
LEARN_CONCEPTS = 60               # concepts to learn, hardest first
LEARN_FAMILIAR = 40               # the ones rated common or known to anyone in tech, folded away
CONCEPT_RATE_KNOWN_EXAMPLES = 30  # concepts the reader marked learned, shown to the rating as known
# A story matches an open problem only if it clears all three. Measured 2026-12-15 with the
# granite embedder on 1,036 live stories and 12 written problems: six unrelated ones (sourdough,
# hiking boots, ...) peaked at 0.766-0.780 against every story, and for six real ones the
# on-topic stories began around 0.83. The z rule alone is not enough: the best of a thousand
# stories always stands out, whatever the problem. One day of news; recheck with more.
PROBLEM_MATCH_COS = 0.83
PROBLEM_STRONG_COS = 0.86         # shown as a strong match
PROBLEM_MATCH_Z = 1.5             # and well above that problem's average, so a broad problem stays short
PROBLEM_MATCHES = 5

# Notifications. Starting values, not yet measured on use, except where noted.
NOTIFY_PLAN_MINUTES = 5           # how often the worker looks for something worth telling
NOTIFY_DAILY_CAP = 6              # pushes in any 24 hours; a digest of several counts as one
NOTIFY_MIN_GAP_MINUTES = 20       # between two pushes; whatever arrives meanwhile goes out together
NOTIFY_EXPIRE_HOURS = 12          # not sent by then (cap, quiet hours), it is no longer news
NOTIFY_QUIET = (22, 7)            # default quiet hours, local to the phone; nothing goes out
NOTIFY_FRESH_HOURS = 6            # a story counts only if first seen (a big one: still covered) this recently
# A big story is worth a notification only when this many outlets cover its thread. Set
# 2026-12-16 from five days of live threads: 23 stories reached 10 outlets, mostly the same
# few events; at 12 it is about one or two threads a day.
NOTIFY_BIG_MIN_OUTLETS = 12
NOTIFY_DIGEST_LINES = 4
NOTIFY_TTL_HOURS = 12             # the push service holds a message this long for a phone that is off
NOTIFY_SOURCE_DOWN_HOURS = 24     # a source failing this long is reported once
NOTIFY_DEVICE_MAX_FAILS = 5       # refusals in a row (not timeouts) before a device is forgotten
PUSH_DEADLINE_SECONDS = 15        # one request to a push service, whole
