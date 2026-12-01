# Test guide

Run all the tests. They don't need a model, API key, internet connection or VIRAT video:

```bash
uv run pytest
```

The vision model and agent tests use **fake models**. They check our code, not Qwen's accuracy.

To test with real video, use the [input video folder](https://drive.google.com/drive/folders/1a2xJoSlGr12KYD3C-KAWdREkG4fetp7Q?usp=sharing). Accept [VIRAT's terms](https://viratdata.org/) before opening or downloading the videos. Then follow the [README](../README.md#analyse-video).

## Main checks

| Area | Examples |
|---|---|
| **Object logging** | "Blue Ford F150 at west car park" is saved with its object type, colour and zone, and can be found by time or object |
| **Loitering** | 119 seconds gives no alert, but 120 does. The 60-second limit works across midnight. Two matching people together can only give a possible alert |
| **Changing scenes** | Three people who each stay for a minute don't count as one person loitering. Someone who leaves and comes back starts a new visit |
| **Repeat visits** | Two visits don't trigger an alert, but three do. Moving between zones counts as one trip. Visits more than 24 hours old aren't counted |
| **Coverage** | Tests cover all four states, as well as missing, old, off-route and contradictory telemetry |
| **Missed detections** | A vehicle missing for 8 frames in a row doesn't start a new visit |
| **Positions and colours** | Ground points match the right zones. A few wrong colours don't split one stay |
| **Failures** | Tests cover unreadable text, invalid model output, a wrong API key, failed saves, duplicate frames and restarts |
| **Event log and timeline** | "Blue Ford F150" is logged with its zone and time. Repeats are grouped. The timeline includes every frame and alert in at most 12 parts, and shows when there were no frames |
| **Video summary** | More than one sentence or an unknown number gets one retry, then a code-written summary is used |
| **Follow-up questions** | "What objects were in the video?" followed by "Which was seen first?" keeps the chat and looks up new evidence. This uses a fake model |
| **Agent** | Invented frames are rejected. Frames from earlier questions can't be cited. Tests also cover retries, the limit on model calls, and unavailable models |
| **Approvals** | Nothing is recorded before a decision. Approved actions are only recorded once, and rejected actions don't run. A pending approval survives a restart |
| **App** | Every scenario opens and is labelled as simulated. Images are hidden by default |

## Emergency response

Run the simulated emergency:

```bash
uv run drone-analyst scenario scenarios/person_down_emergency.yaml
```

Someone is on the ground, and one frame can't be read. Check that:

1. The first person-down frame raises **one critical alert**.
2. It says **"Unverified: check now"**.
3. The unreadable frame is marked as failed and doesn't clear the alert.
4. Later person-down frames update the same alert.

The automated tests also check emergencies with **no telemetry**, an **unusable image** or a **late frame**. The prototype doesn't contact emergency services.

## Add a scenario

Add a YAML file to `scenarios/` and set its expected alerts **before you run it**. The tests will include it automatically.

Text frames use a small set of words, such as "Grey car parked at car park (west)". If the text can't be read, that frame's analysis fails. It's never treated as "all clear".

## Experiments

| Experiment | What it checks | Limits |
|---|---|---|
| `evals/coverage_experiment.py` | Alerts with coverage tracking on and off | 10 simulated cases written for this project. This isn't a benchmark |
| `evals/scale_test.py` | Saving, searching and restarting with many frames | Uses simulated text and doesn't include model time |
| `evals/agent_check.py` | Objects, a follow-up, a recommendation and a summary using real Qwen. It rejects any suggested action | One simulated scenario. The latest fixes weren't tested with real Qwen. It uses RunPod credit and saves new results without the `_v1` or `_v2` ending |
| `evals/compare_labels.py` | Qwen's people and vehicle counts, colours and vehicle types | Small sample from one camera. A person reviewed the eight labels. Doesn't score zones, activities or tracking |
