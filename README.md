# Drone Security Analyst Agent

This prototype looks for **loitering**, **repeat vehicle visits** and a possible **person down**. It also records what the drone could see at each moment, because **"not seen" doesn't mean "not there"**.

- **Models describe; code decides.** Qwen3.5-9B describes frames. Tested Python code handles zones, visits, coverage and alerts.
- **Alerts show how strong the evidence is:** `confirmed`, `possible` or `unverified`. They link to the frames used as evidence.
- **The analyst agent checks its sources.** It can only cite frames returned by its tools for that question. This doesn't prove that they support the answer.
- **A person approves every suggested action.** All actions are simulated.

**Demo video:** [Google Drive](https://drive.google.com/file/d/1vZNWPNcBe13CvPjqk5Wg6VWWAsU8mlYf/view?usp=sharing)

## Main design choices

| Choice | Why |
|---|---|
| Models describe; code decides | The same saved detections give the same alerts, and the rules can be tested without a model |
| Track coverage | The drone can't watch everywhere, so a gap doesn't prove that someone left |
| Qwen gives a ground point; code chooses the zone | Fixed boundaries give more consistent zones than asking the model to choose |
| One frame per request | Each frame is analysed separately. This version hasn't been evaluated with real Qwen yet |
| SQLite and Weaviate | SQLite keeps the full record and finds exact matches. Weaviate searches descriptions by meaning |
| One agent with read-only tools | Every question uses the same evidence. More agents would add delay without a separate job |
| Streamlit without a separate API | This is a single-user prototype with a short deadline |

See the [architecture](docs/architecture.md) for diagrams and more detail.

## Quick start (no model or API key needed)

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
uv run drone-analyst scenario scenarios/loitering_patrol_gap.yaml
```

```bash
uv run streamlit run src/drone_analyst/app.py
```

To see one patrol's event log:

```bash
uv run drone-analyst log loitering_patrol_gap
```

In the app, click **Load simulated scenarios**. Alerts, filters and the coverage timeline work without a model. The analyst chat and Qwen summary need a live model, and meaning search needs Weaviate.

## Analyse video

1. Follow [docs/runpod-setup.md](docs/runpod-setup.md), then copy `.env.example` to `.env` and fill it in.
2. Test the model with a made-up image:

   ```bash
   uv run drone-analyst check-model
   ```

3. Analyse a video. **Frames will be sent to your model server.** Start with 60 seconds:

   ```bash
   uv run drone-analyst video dataset/VIRAT_S_000101.mp4 --mode fixed --start 50 --seconds 60
   ```

   `--mode patrol` uses the simulated drone view. `--recorded` only uses saved model output, and needs the matching video. Each run replaces that patrol's earlier results.

4. If you want meaning search, send the patrol's descriptions to Weaviate. Images aren't uploaded:

   ```bash
   uv run drone-analyst index VIRAT_S_000101-fixed
   ```

**Input videos:** [Google Drive folder](https://drive.google.com/drive/folders/1a2xJoSlGr12KYD3C-KAWdREkG4fetp7Q?usp=sharing). Before opening or downloading the videos, read and accept VIRAT's terms at [viratdata.org](https://viratdata.org/). The terms limit sharing, so the videos aren't stored in this repo. Put the downloaded files in a `dataset/` folder in the repo root. This project uses `VIRAT_S_000101.mp4` and `VIRAT_S_000102.mp4` from VIRAT Ground Release 2.0 (`videos_original`). The zones only suit this camera view, so other videos need their own zones in `config/site.yaml`.

## What's real and what's simulated

| Part | Real or simulated? |
|---|---|
| VIRAT video | Real **fixed-camera** footage, not drone footage |
| Drone view | Simulated by moving a crop across the fixed view |
| Telemetry and clock times | Simulated |
| Text frames | Written for testing. They test the logic, not the vision model |
| Actions | Simulated |

## Tests and experiments

```bash
uv run pytest
```

```bash
uv run python evals/coverage_experiment.py
```

```bash
uv run python evals/scale_test.py 86400
```

See the [test guide](docs/testing.md) and [saved results](evals/results/).

## Documentation

- [Feature spec](docs/feature-spec.md)
- [Architecture](docs/architecture.md)
- [Test guide](docs/testing.md)
- [RunPod setup](docs/runpod-setup.md)

## AI tools used

We used **Claude Code** as an AI assistant for design, research, coding, testing, debugging, experiments and documentation. **Qwen3.5-9B** describes frames and powers the agent. Weaviate turns descriptions into vectors for search.

**How this affected the work:** We wrote the prompts given to Claude Code and used it for tasks such as setting up the databases and simulated data. Tests with real Qwen and the RunPod logs helped improve the model setup, zone mapping, frame requests, recommendations and summaries. The report, submitted separately, covers results, limitations and our contributions.

## Dataset credit

This project uses VIRAT Ground Release 2.0. Reference: S. Oh, A. Hoogs et al., "A Large-scale Benchmark Dataset for Event Recognition in Surveillance Video", CVPR 2011.
