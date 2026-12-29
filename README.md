# SeyedVid

24/7 CPU video worker on GitHub Actions.

- Prompt queue: GitHub Issues (label `video`), or a Telegram bot (optional).
- Model: **Wan 2.1 T2V 1.3B**, 4-step distilled GGUF (`lightx2v/Wan2.1-T2V-1.3B-Distill-Models`
  conversion), run with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) on CPU.
- Output: MP4 (H.264 + AAC). Default 832×480, **10 minutes** (9601 frames @ 16 fps).
  SeyedVid is long-only: requests shorter than 600 seconds are raised to 600 seconds;
  `SEYED_MAX_SECONDS` can raise the upper limit for longer renders.
  Requests are generated as Wan-safe chunks and stitched into one MP4
  (set `SEYED_CHUNK_LONG=0` to try one long model window).
- Sound: worker renders generate one full-length soundtrack from **MusicGen-small** (CPU)
  after their video chunks are ready; if audio generation fails or times out, the worker
  delivers the video with silence.
- Loop: every 6-hour job queues the next one with `workflow_dispatch` (no PAT needed), and a
  6-hour `schedule` is the backup trigger. A `concurrency` group keeps exactly one worker running.

## Why not the CausVid LoRA?

stable-diffusion.cpp does not support CausVid LoRA for Wan 2.1 1.3B. CausVid is causal
(frame-by-frame), so it needs a new sampling mode that sd.cpp does not implement
([issue #973](https://github.com/leejet/stable-diffusion.cpp/issues/973)).

Instead we use lightx2v's **4-step distilled full model** for Wan 2.1 T2V 1.3B. It is
non-causal and samples like a normal Wan model (4 steps, cfg 1, euler, simple, flow-shift 7).
The GGUF file has exactly the same 825 tensor names as the `calcuis/wan-1.3b-gguf` file that
sd.cpp documents for Wan 2.1 T2V 1.3B, so sd.cpp's normal Wan loader accepts it.

## Before your first run

Merge these files into the **default branch**. `workflow_dispatch` only runs a workflow file
that exists on the default branch, and the chain always dispatches the default branch.
The repository must be **public** (free standard runners, 4 vCPU / 16 GB RAM) for a 24/7 loop.

## Step 1: measure the real runner time (bench)

Run **Actions → Video bench (Wan 2.1 1.3B, CPU) → Run workflow**. It also runs automatically
when `.github/workflows/video-bench.yml` changes on `main`.

The job downloads sd.cpp plus models, generates one clip with sound, and writes a table to the
job summary: CPU/RAM/disk, model prep time, sampling time, decode time, audio time, total
wall time, and the MP4 (also uploaded as the `video-bench` artifact).

Use bench to:

1. Confirm the model loads and the clip looks right (picture and sound).
2. Set `SEYED_ESTIMATED_CLIP_MINUTES` in `.github/workflows/video-worker.yml` to the measured
   wall time for 49 frames (it currently is `95`: real runs for 49 frames took 73 and 90 min).
3. Pick the decoder for the worker: `tae` (tiny decoder, low RAM, fast, slightly softer) or
   `vae` (full Wan VAE, heavier RAM/time; uses `--vae-tiling`).

The bench workflow intentionally sets `SEYED_MIN_SECONDS=1`, so it can measure short test
clips without changing the worker's long-only behavior. Its **Seconds** input (for example
`10`, `180`, or `600`) overrides **Frames**. For a multi-minute render, use the worker so
completed chunks can be resumed between runs.

## Step 2: start the 24/7 loop

Run **Actions → Video worker (24/7 loop) → Run workflow** once, wait for the `schedule`,
or push a change to `.github/workflows/video-worker.yml` or `scripts/seyedvid.py` on `main`
(that pushes trigger the worker automatically).
Each worker job:

1. Queues the next worker run (`workflow_dispatch`) and then processes the queue.
2. Takes the oldest open issue that has the `video` label (or a title starting with `[video]`).
3. Generates the clip, uploads it as an asset of the `videos` release, posts the link in the
   issue, adds `done`, and closes the issue. For each request, every Wan-sized chunk
   is uploaded immediately under a deterministic issue/fingerprint name; the worker can finish
   several chunks in one run and resumes at the first missing chunk in the next run.
4. Stops taking new prompts when there is not enough budget left for the next request. The
   estimate is `SEYED_ESTIMATED_CLIP_MINUTES` scaled by the frame count, plus
   `SEYED_AUDIO_MINUTES` when sound is on, plus 3 minutes of margin. Long requests use their
   own chunk-by-chunk budget check so a nearly finished video can still be finalized.
5. If a clip is still running when the budget ends, the process is stopped, the issue stays
   open, and the next run retries it. Completed long-video chunks are not discarded.

To stop the loop: cancel the queued worker run and disable the workflow
(**Actions → Video worker → ⋯ → Disable workflow**).

### Failure backoff

If a worker job fails (for example a broken download before the worker starts), the queued
next run would start right away and fail again. The last step of the job runs only on
failure and sleeps first:

- It counts consecutive failed `video-worker.yml` runs before this one and sleeps
  `600 s × 2^count`, capped at `7200 s` (10 min, 20, 40, ... up to 2 h).
- A successful run resets the delay to 10 min.
- If the script itself is unavailable (for example checkout failed), it falls back to
  `sleep 900`.
- Tune it with `SEYED_BACKOFF_BASE_SECONDS` and `SEYED_BACKOFF_MAX_SECONDS` in the worker
  workflow. Test the delay with `python3 scripts/seyedvid.py backoff --dry-run`.

## Queue a prompt

**Issues → New issue → Video request.** Write the prompt in English (best results for Wan).
The duration defaults to **600 seconds (10 minutes)** and shorter values are raised to that
minimum; optionally choose a longer duration up to `SEYED_MAX_SECONDS`, and a seed (default is
the issue number). You can also open an issue titled `[video] <prompt>`.

## Duration and sound

- **Duration:** SeyedVid is long-only. The **Seconds** field defaults to 600 seconds and
  `SEYED_MIN_SECONDS` (600 by default) sets the minimum; shorter requests are raised to that
  minimum and the issue comment says so. The maximum is `SEYED_MAX_SECONDS` (600 by default).
  Frames are the nearest `4n+1` for 16 fps: 600 s = 9601, 720 s = 11521. Telegram also accepts
  a suffix such as `10 minutes` or `۱۰ دقیقه`. Raise `SEYED_MAX_SECONDS` for longer requests;
  chunking and resumption scale with the requested frame count.
- **Long videos:** Wan 2.1 T2V is most reliable at 81 frames (about 5 s). With the default
  `SEYED_CHUNK_LONG=1`, every request is split into valid chunks of at most 81 frames,
  each chunk gets a deterministic distinct seed, and ffmpeg joins them and trims the final
  file to the requested frame count. In the worker, chunks are stored as release assets and
  resumed across Actions runs (`SEYED_RESUMABLE_LONG=1`), so a ten-minute request does not
  have to fit into one 360-minute job. One soundtrack is generated for the full duration after
  the image chunks are complete. This is a multi-shot stitch, not a guarantee of one continuous
  camera move; for a truly continuous long shot, use an I2V/VACE continuation workflow or a
  model trained for long videos. Set `SEYED_CHUNK_LONG=0` only to experiment with one long
  model window (quality may degrade).
- **Time grows with length:** the historical 49-frame (3 s) benchmark took 73–90 min on the
  runner, and the historical 5 s benchmark needs about 150 min. A multi-minute request needs
  many model runs and can take hours or days;
  the worker budget is 340 minutes with a 360-minute job limit, and its persistent chunks let
  later runs continue. At the current settings, a 600-second request is 120 Wan-sized chunks
  and will need many CPU worker runs. Use the bench workflow to measure a long request before
  relying on it.
- **Sound:** the worker generates a MusicGen-small soundtrack from a scene description with
  the prompt (`Ambient soundtrack and sound effects for this scene: <prompt>`) and muxes it
  into the MP4 (AAC 128 kbps, 0.5 s fade-out). Worker clips generate one soundtrack after all
  image chunks are ready, with a deadline tied to the worker budget; stop with `SEYED_AUDIO=0`
  for silent clips. The bench workflow can still generate short test clips with
  `SEYED_MIN_SECONDS=1`.
- **If audio fails or times out** the clip is still delivered, without sound, and the comment
  shows `صدا: ندارد (ساخت صدا خطا داد)`. For long renders the silent fallback is saved with the
  other release assets so a later run can finish the MP4 without repeating MusicGen.
  MusicGen-small weights are CC-BY-NC 4.0 (non-commercial).

## Telegram bot (optional)

Send a prompt to a Telegram bot, get the video back in the same chat.

Setup:

1. In Telegram, open [@BotFather](https://t.me/BotFather), send `/newbot`, and copy the token.
2. In the GitHub repository: **Settings → Secrets and variables → Actions → New repository
   secret**. Name: `TELEGRAM_BOT_TOKEN`. Value: the token from BotFather. Do not commit the
   token to the repository and do not paste it in an issue.
3. Optional: create a repository **variable** `TELEGRAM_ALLOWED_CHAT_IDS` with your numeric
   chat id (comma-separated for more people). If it is empty, any chat that finds the bot can
   queue videos. Send `/id` to the bot to see the chat id.
4. Start the worker (**Actions → Video worker → Run workflow**) if it is not running yet.
   A worker that is already running keeps the old environment until its next chained run, so
   re-run (or cancel and run) the workflow once after adding the secret.

How it works:

1. A background poller in the worker long-polls Telegram `getUpdates` (25 s wait) for the
   whole job, so it keeps working while a clip renders.
2. Each text message becomes an issue with labels `video` and `telegram` within seconds, and
   the bot replies `✅ پرامپت ثبت شد (#N)`. The main loop wakes at once when a new issue
   appears.
3. When the clip is ready, the bot sends the video in reply to that message, with the prompt,
   seed, and release link. On failure it sends a short error message with the issue link.
4. Commands: `/start` or `/help` shows usage, `/id` shows the chat id. Other `/...` messages
   are ignored.
5. Duration: end the message with `600s`, `10 minutes`, or `۱۰ دقیقه`
   (Persian digits work too). The bot confirms the duration and clamps it to
   `SEYED_MIN_SECONDS`–`SEYED_MAX_SECONDS` (600–600 seconds by default), so short requests
   are raised to ten minutes. Long requests use stitched, resumable chunk storage.

Notes:

- Prompts sent during a clip are registered and confirmed immediately, and render later.
  Clips are still rendered one at a time, oldest issue first, so videos come out in the order
  the prompts arrived.
- If no worker job is running (between jobs, or after a stop), Telegram keeps the messages for
  up to 24 hours and the bot handles them when the worker is back.
- Telegram duplicate detection uses the hidden marker in each issue body
  (`<!-- tg:chat_id:message_id -->`), and processed updates are confirmed on Telegram.
  Multi-minute chunk state is separate and stored as release assets, not in Telegram.
- Delivery: video by release URL when the file is ≤ 20 MB, multipart upload when ≤ 50 MB,
  otherwise a text message with the link.
- Without the `TELEGRAM_BOT_TOKEN` secret the bot is off and the worker only uses the issue
  queue.
- Test the token and pending messages once with `python3 scripts/seyedvid.py telegram` (needs
  `GITHUB_TOKEN`, `GITHUB_REPOSITORY`, `TELEGRAM_BOT_TOKEN`).

## Settings (`.github/workflows/video-worker.yml`)

| Variable | Default | Meaning |
|---|---|---|
| `SEYED_SECONDS` | `600` (worker) | Default duration; overrides `SEYED_FRAMES` |
| `SEYED_MIN_SECONDS` | `600` | Minimum duration; shorter requests are raised to this value (`1` only for short benchmarks) |
| `SEYED_FRAMES` | unset | Optional frame override; `4n+1`, clamped to the duration range and overridden by seconds. With no duration settings, the default is 9601 frames (600 s). |
| `SEYED_MAX_SECONDS` | `600` | Longest video a request can ask for (configurable) |
| `SEYED_CHUNK_LONG` | `1` (worker) / `1` (local) | `1` stitches requests over 81 frames; `0` sends one long model window |
| `SEYED_RESUMABLE_LONG` | `1` (worker) | `1` persists long-video chunks and resumes them across Actions runs |
| `SEYED_AUDIO` | `1` (worker) / `0` (local) | `1` adds a MusicGen soundtrack, `0` = silent |
| `SEYED_AUDIO_MODEL` | `facebook/musicgen-small` | Audio model |
| `SEYED_AUDIO_MINUTES` | `10` | Audio estimate/reserve; long audio uses the worker deadline |
| `SEYED_STEPS` | `4` | Steps (the 4-step distill model uses 4) |
| `SEYED_WIDTH` / `SEYED_HEIGHT` | `832` / `480` | Resolution |
| `SEYED_FPS` | `16` | Output fps |
| `SEYED_DECODER` | `tae` | `tae` or `vae` |
| `SEYED_WORK_BUDGET_MINUTES` | `340` | Work time before the worker exits (job limit is 360) |
| `SEYED_ESTIMATED_CLIP_MINUTES` | `95` | Measured time for 49 frames; scaled by frames (approximate for stitched clips) |
| `SEYED_POLL_SECONDS` | `60` | Queue (and Telegram) poll interval when idle |
| `TELEGRAM_ALLOWED_CHAT_IDS` | empty | Optional repository variable; allowed chat ids |
| `SEYED_EXTRA_ARGS` | empty | Extra sd-cli flags (optional) |
| `SEYED_SDCPP_TAG` | empty | Pin a sd.cpp release tag (empty = latest) |

## Files

- `scripts/seyedvid.py` — download, generate, bench, worker, Telegram bot, audio setup, chain dispatch (stdlib only).
- `scripts/seyedvid_audio.py` — MusicGen text-to-audio helper (runs in the `.seyedvid/audio/venv` venv).
- `.github/workflows/video-bench.yml` — manual timing test.
- `.github/workflows/video-worker.yml` — 24/7 chained worker.
- `.github/ISSUE_TEMPLATE/video.yml` — prompt form (adds label `video`).
- `.seyedvid/` — cached sd.cpp and models (gitignored, cached by Actions).
- `out/` — generated MP4/log (gitignored, uploaded as artifact in bench).

## Models and disk

| File | Size |
|---|---|
| `wan2.1-t2v-1.3b-4step-distill-Q8_0.gguf` | 1.54 GB |
| `umt5-xxl-encoder-Q5_K_M.gguf` | 4.15 GB |
| `wan_2.1_vae.safetensors` | 0.25 GB |
| `taew2_1.safetensors` | 0.02 GB |

| `models--facebook--musicgen-small` (audio) | 2.6 GB |

About 6 GB of video models plus 2.6 GB of audio model. The audio cache
(`.seyedvid/audio/hf`, key `seyedvid-audio-v1`) holds only the model. The torch CPU venv
(`.seyedvid/audio/venv`, about 1.3 GB) is not cached: the worker installs torch and
transformers on each fresh runner (a couple of minutes). The Actions cache limit is 10 GB,
so the total stays below it. The standard `ubuntu-latest` runner has 4 vCPU / 16 GB RAM /
14 GB SSD in a public repository (2 vCPU / 8 GB RAM in a private one), so keep the
repository public.

## Notes

- **GitHub terms:** GitHub's Actions terms say free hosted runners are for producing, testing,
  deploying, or publishing the repository's own project, and not for unrelated continuous
  workloads. A 24/7 bot on a public repo can be limited by GitHub. If that becomes a problem,
  run the same worker on a self-hosted runner or a free GPU (for example Kaggle T4 x2).
- Measured runner time for 49 frames at 832×480, 4 steps, `tae`: 5391 s (about 90 min) and
  4385 s (about 73 min) for the first two real clips. Audio adds a few minutes.
- MusicGen-small is tuned for music and ambience, not speech. The soundtrack is generated
  with the same prompt as the video, so it fits the scene only loosely.
- The `videos` release holds all output MP4s plus resumable long-video chunk and soundtrack
  assets. Release assets are limited to 2 GB each.
- The 4-step GGUF is a community conversion (anonymous Hugging Face account) of
  `lightx2v/Wan2.1-T2V-1.3B-Distill-Models`. Swap the URL in `scripts/seyedvid.py` if you
  prefer another conversion.
