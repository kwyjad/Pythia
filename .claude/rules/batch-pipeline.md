---
paths:
  - "pythia/llm_batch.py"
  - "horizon_scanner/hs_batch.py"
  - "horizon_scanner/horizon_scanner.py"
  - "forecaster/cli.py"
  - "forecaster/providers.py"
  - "scripts/ci/*batch*.py"
  - "scripts/ci/poller_rearm.py"
  - "scripts/ci/check_pipeline_active.py"
  - ".github/workflows/pythia_pipeline_stage.yml"
  - ".github/workflows/poll_llm_batches.yml"
---

# The Batch-API staged pipeline and its poller

Governs batch submission, collection, replay and the poller chain. The stories behind these rules are in `docs/failure_modes/`.

- Per-event-loop state is keyed by the LOOP OBJECT (weakly) or by `providers.loop_token`, never by `id(loop)`: `asyncio.run` closes its loop and the next one may take its address, so an id-keyed registry handed a new loop the dead loop's semaphore, HTTP client and prompt-cache warm-gate lock. Whether it did depended on the heap, which is why `test_event_loop_safety` passed or failed with test order. A token in the KEY prevents aliasing but not the leak: the warm gate kept every closed loop's locks in a plain module dict until 2026-10-08, so the state itself is held per loop object, weakly.
- A batch request id is never made by cutting a name short: two names that share their first letters become one request, and one answer is stored as both. A name too long for the id is hashed (`forecaster.cli._batch_model_key`), and a test gives every prompt lane its own id.
- Any provider batch must contain exactly one model — group by `(provider, model_id)`, never by provider alone.
- Any key used to replay stored LLM output across process boundaries must be scoped to the execution that created it.
- A batch-pipeline stage must never depend on batch-submission SUCCESS to find its own identity — the sync fallback is only a fallback if the stage can still start.
- A batch that yields nothing must record the provider's terminal state; "collected" with zero results is indistinguishable from success in every downstream view.
- "Lost discount" must be measured against what this pipeline actually batches — a provider is not a unit of batchability, a call family is.
- `POLLER_MAX_CHAIN × POLLER_TICK_MINUTES` must always exceed `PYTHIA_BATCH_MAX_WAIT_H` — never hardcode the cap, and never raise the wait ceiling without re-deriving it.
- Every workflow input that shapes a stage's cost or scope must be carried in the batch-state artifact — the poller, not a human, launches stages 2..N.
- In `pythia_pipeline_stage.yml`, never write a bare truthiness test on a boolean input — compare against `true` and `'true'` (or `!= true && != 'true'`), because the poller, not the UI, launches most stages.
- A provider accepting a batch at creation proves nothing — its asynchronous validator is the acceptance, so a submit must watch the batch leave `validating` and never persist a batch it has not seen validated. And a validator rejecting the file it was just handed is a provider-side INCIDENT measured in hours, not a race a re-upload cures in seconds: the guard retries on a time budget shared across the process (`PYTHIA_OPENAI_BATCH_SUBMIT_BUDGET_MIN`), re-creates against the SAME file first so "not visible yet" can be told from "refused", and announces every rejection where a person looks.
- A collect stage RE-BATCHES every request that never got a batch result — bounded by `PYTHIA_BATCH_RESUBMIT_WAIT_MIN` and never past `PYTHIA_BATCH_MAX_WAIT_H` from the original submit, stragglers cancelled, WAITED ON until the cancel settles, and then salvaged — before it falls back to synchronous calls: the sync path is the fallback of last resort, and the request bodies plus most of a day's wait budget are still in hand when a batch is rejected.
- A cancel is asynchronous at every provider and the completed items are readable only from the batch's TERMINAL state (OpenAI `cancelling` lasts up to ten minutes and only `cancelled` carries an output file; Anthropic's `results_url` is null until `ended`): cancel, wait for it to settle (`cancel_and_salvage`, bounded by `PYTHIA_BATCH_CANCEL_SETTLE_SEC`), THEN collect. Cancel-then-fetch salvages nothing, every row expires, and the sync fallback pays a second time for items the provider will bill at batch price — for a straggler re-batch, dearer than never re-batching.
- The collect-stage drain is ONE function (`llm_batch.drain_pending`) shared by HS and the forecaster: a poll is RETRIED before a batch is sent to sync (one Gemini 5xx on the stage's single GET sent a whole family to full price, and the paid results were then skipped as terminal when a later stage collected them), and a batch still in flight at collect is waited on in-process, bounded, then cancel-and-salvaged — never left running while the sync fallback pays for the same items. The drain's wait and the re-batch share one budget, `PYTHIA_BATCH_RESUBMIT_WAIT_MIN`.
- A file-access rejection at the collect re-batch is re-asked on a ladder until the re-batch window closes (the window is exactly what a multi-hour provider incident needs); a deterministic rejection (`mismatched_model`) is asked once. Before this the collect stage spent ten minutes on the guard and eighty on nothing.
- The provider circuit breaker is a statement about SYNC calls: in a collect stage the replay is consulted first and the breaker applies only to the sync fallback, because a member's answer is usually already paid for at batch price and skipping the provider orphaned it and wrote a partial ensemble.
- A signal handler installed for a wait raises `SystemExit(128 + signum)`, never `KeyboardInterrupt`: the forecaster's `main()` catches the latter as "Interrupted by user" and exits 0, so a stage killed mid-wait read green with no forecasts written.
- A submit that created fewer provider batches than it wanted says so where a person looks ("N of M provider batch(es) submitted" and a `::warning` per failed group), because a stage that goes green with zero batches and `pending: []` in its state artifact is indistinguishable from one that batched everything until the bill arrives. The stage still stays green — rows stay pending — and the canary (`poll_llm_batches.yml`, input `canary`) is asked BEFORE a run whether each provider will accept our batches today.
- A cache flag that is on in the workflow proves nothing — only a non-zero `cache_read_input_tokens` does.
- A provider batch object is the only account of a validation failure there is, and it expires upstream long before anyone opens an artifact — capture it at collect time, and record a fetch failure's status and body rather than dropping the entry.
- A shadow assessment that no stage acts on is a family no stage WAITS on: the RC shadow arm's batches (and since Dec 2026 the prompt lanes', family `spd_lane`) are `NON_BLOCKING_FAMILIES`, left out of the poller's gate and the collect drain, collected when finished and cancelled at the last stage. A shadow that can delay production is not a shadow.
- The poller dispatches a stage only when its run listing reaches back to the pipeline's batch state: a stage run always follows the state that asked for it, so a listing that stops short cannot say the stage never ran, and a failed listing is unknown, never empty (`poll_llm_batches.UNKNOWN_OUT_OF_WINDOW`, `LISTING_UNAVAILABLE`). On 7 Oct 2026 a rehearsal's fresh state reopened the activity gate and the 30-run listing had lost three finished pipelines, which the poller re-dispatched.
- A scheduled job fires only on the days its work can exist: the poller's backstop cron runs from the 13th to the 17th, because every submit stage ignites the poller itself with retries; a year-round `*/15` cron was delivered four to six times a day to find nothing on about 26 days a month.
- A listing that finds nothing to wait on is not an idle answer: whenever the poller is about to stop re-arming, empty listing or not, it asks the artifact listing (`check_pipeline_active.read_state`) first, and only a definite `idle` (or a STALLED pipeline) ends the chain. A re-arm dispatch the API refuses does not end it either: `scripts/ci/poller_rearm.py` retries with backoff for ten minutes, then keeps polling inside the job (every 5.5 minutes, dispatching stages, retrying the re-arm after each poll) until 225 minutes into a job whose limit is 240, and only then goes red and leaves recovery to the backstop cron (every two hours, 13th to 17th). Diagnostic dispatches (`canary`, `inspect_*`) run in `poll-llm-batches-diagnostic`, so a hold never queues them and a cron tick never cancels them; stages are in `pythia-resolver-db`, so a held poll can neither block nor cancel one.
- The final stage resolves its HS epoch from `llm_batches`, then the durable `hs_stage_state` `pipeline_run_id` row, and only then "newest `hs_runs`": a submit stage where every provider group failed is a legitimate GREEN outcome with no `llm_batches` row, and a manual HS run landing between submit and collect would otherwise pin another run's question set.

## See also

- Model ids, prices, cache breakpoints and provider refusals: `models-providers.md`. Which run a question belongs to: `test-mode.md`.
