"""Every threshold and weight, with what it was calibrated on.

The clustering numbers are specific to the embedding model: change EMBED_MODEL and
they must be recalibrated with spikes/calibrate_cluster.py.
"""

EMBED_MODEL = "ibm-granite/granite-embedding-small-english-r2"
EMBED_DIM = 384

# Story clustering: average linkage. Calibrated 2026-12-15 with
# spikes/calibrate_cluster.py on 386 Kagi News headlines (62 events, one day):
# 0.87 gave pairwise precision 0.98 and recall 0.65. Centroid linkage needed 0.91
# for the same precision and lost a quarter of the recall. See docs/PLAN.md §12b.
CLUSTER_JOIN = 0.87
CLUSTER_SIGMA_HOURS = 72.0   # width of the Gaussian time kernel
CLUSTER_ACTIVE_HOURS = 96.0  # stories older than this are not join candidates

# Exact-match windows.
URL_MATCH_DAYS = 14        # same canonical URL joins the same story within this
TITLE_KEY_MIN_TOKENS = 4   # shorter titles ("Update") are too generic to match on

# Ingestion.
MAX_ITEM_AGE_DAYS = 7      # feeds that publish their whole archive are cut here
SUMMARY_MAX_CHARS = 1000
RESOLVE_TITLES_PER_RUN = 5

# Fetching.
FETCH_CONCURRENCY = 6
HOST_JITTER_SECONDS = (0.3, 1.5)
BACKOFF_CAP_MINUTES = 24 * 60
WORKER_TICK_SECONDS = 30
