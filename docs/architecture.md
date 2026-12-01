# System architecture

## 1. The main idea

A patrol drone can't watch everywhere at once, so **"not seen" doesn't mean "not there"**. The system records what it saw, and which zones it could check at the time. Visits and alerts use both.

| Detection | Question | Why coverage matters |
|---|---|---|
| **Loitering** | Has a matching person stayed in a zone too long? | Two sightings 8 minutes apart don't prove 8 minutes of presence. |
| **Frequency threshold breach** | Has a matching vehicle visited the site too often? | Two sightings are only two visits if we know it left in between. |

A possible **person down** raises an alert from one frame.

### Design rules

1. **Models describe; code decides.** The vision model reports what is visible. Python code handles time, visits, coverage and alerts.
2. **Alerts don't need the agent.** Video alerts do need the vision model.
3. **A failure is never "all clear".** Failed analysis is saved as a coverage gap.
4. **Every alert links to evidence frames.**
5. **A person approves every suggested action.** All actions are simulated.

### Status

| Part | Status |
|---|---|
| Text frames, simulated telemetry, coverage, visits, alert rules, SQLite, restarts | Built and tested |
| Video sampling, fixed view, simulated drone view | Built and tested; also run on 48 seconds of VIRAT video in each view |
| Qwen client, output checks, saved model output | Built and tested. Version 1 also ran on 60 VIRAT frames, and all responses were valid, but its zones and some colours were unreliable. Version 2 fixed most of the zone problems, but Qwen copied answers between frames, repeated one car and missed people. **Version 3 wasn't tested with the real model** |
| LangGraph agent and summaries | Built, with tests using a fake model. Also tested twice with real Qwen on one simulated scenario. Both tests answered the object questions correctly but found other problems. **The latest fixes weren't tested with real Qwen** (see `evals/results/`) |
| Action approvals | Built and tested with a fake model. **Not tested with real Qwen** |
| Streamlit app | Built and tested. Alerts, the event log, timeline, coverage and meaning search were checked in a browser with simulated scenarios. The automated app tests don't call the live model |
| Weaviate text search | Built, and tested on Weaviate Cloud with simulated frames only |
| Coverage and scale experiments | Finished. Results are in `evals/results/` |
| CLIP image search | Not built |

## 2. Components

```mermaid
flowchart LR
    subgraph laptop["Laptop"]
        text["Text frames"] --> parser["Text parser"]
        video["Video"] --> sampler["OpenCV sampler<br/>fixed or drone view"]
        tel["Simulated telemetry"] --> pipeline
        client["Qwen client<br/>checks JSON"]
        client <--> saved[["Saved model output"]]
        parser --> pipeline["Coverage, visits<br/>and alert rules"]
        client --> pipeline
        pipeline --> db[("SQLite<br/>full record")]
        sampler --> images[["Saved frames"]]
        images --> client
        images --> ui
        db --> agent["LangGraph agent"]
        db --> ui["Streamlit app"]
        agent --> ui
    end
    subgraph runpod["RunPod Serverless"]
        qwen["vLLM worker<br/>Qwen3.5-9B"]
    end
    subgraph cloud["Weaviate Cloud"]
        index[("Frame search index")]
    end
    client <-->|HTTPS| qwen
    agent --> qwen
    db -->|descriptions and details| index
    index --> ui
```

**Why no separate API or worker process?** This is a single-user prototype with a short deadline. Streamlit calls the Python code directly. Production would separate the API, workers and user interface.

| Mode | Input | Model needed? |
|---|---|---|
| **Simulated** | Text frames and simulated telemetry | No |
| **Recorded** | Video frames and saved model output | No |
| **Live** | Video frames sent to Qwen | Yes |

New agent questions need a live model. **Recorded output is never presented as live.** Recorded mode also needs the matching video. VIRAT files aren't stored in the repo. They're in the [input video folder](https://drive.google.com/drive/folders/1a2xJoSlGr12KYD3C-KAWdREkG4fetp7Q?usp=sharing). Accept [VIRAT's terms](https://viratdata.org/) before opening or downloading them.

## 3. From frame to alert

```mermaid
flowchart TD
    frame["Frame"] --> analysis{"Valid analysis?"}
    frame --> match["Match telemetry to a viewpoint"]
    analysis -->|yes| detections["Detections"]
    analysis -->|"no, after 1 retry"| failed["Failed"]
    match --> coverage["Coverage for each zone"]
    analysis --> coverage
    failed --> coverage
    detections --> emergency["Person-down rule"]
    detections --> visits["Link sightings into visits"]
    coverage --> visits
    visits --> rules["Loitering and frequency rules"]
    emergency --> alert["Alert and evidence frames"]
    rules --> alert
```

Text frames aren't retried. Every sampled frame is saved, even if nothing is found or analysis fails.

### Video

- **Sampling:** one frame per second, with one frame in each request. Versions 1 and 2 sent groups of four. In version 2, Qwen gave every frame identical detections in 13 of 15 groups. Version 3 also removes the wait of about 3 seconds for a group to fill.
- **Fixed view:** the full frame, resized from 1920×1080 to 1280×720.
- **Simulated drone view:** a 960×540 crop at its original resolution. It follows a repeating route, and **the model only sees the crop**. This creates coverage gaps, but doesn't copy real flight, changes in height or angle, or motion blur. Moves between stops are instant. It can't show how well detection works from the air.
- **Separate records:** each video and view has its own visit counts. We don't know how much time passed between the two videos.
- **Clock:** video times and telemetry are simulated.

### Model output

The request includes a JSON schema that only allows the requested frame ID. Qwen gives a point where each subject touches the ground, and **code chooses the zone** from fixed boundaries in `config/site.yaml`. In version 1, Qwen chose the zone itself. It put most people near the bollards in the wrong zone, and its answers changed between requests.

 Pydantic then checks the output. The code also rejects missing, repeated or reordered frame IDs. It removes one repeated object. If there are more repeats, or the list is full, it rejects the answer, because some people or objects may be missing. The retry uses temperature 0.4, as temperature 0 would probably give the same answer. If that fails too, the frame becomes a coverage gap and can't raise a person-down alert. Valid JSON can still describe the scene wrongly, so accuracy needs its own test.

Each saved output is linked to the model, prompt, schema and exact image. Zones are worked out later, so changing a boundary doesn't need another model run. Changing any of these means the old output won't be reused.

### Coverage

| State | Meaning | Can it help show absence? |
|---|---|---|
| `observed` | In view, and analysis worked | Yes, but the model may still miss something |
| `unusable` | In view, but the image was poor or analysis failed | No |
| `not_in_view` | Not fully inside this view | No |
| `unknown` | Telemetry is missing, old, incomplete, off-route or contradictory | No |

`config/site.yaml` lists each zone and the viewpoints that show **all of it**. A wall and roof overhang hide parts of this scene, so `observed` only means the visible ground. Moving objects can also block the view, and the system doesn't detect that.

### Visits

For video, nearby detections over a few seconds share their most common colour. This helps stop one wrong colour from splitting a visit. The colour Qwen first reported is also saved. People who cross paths can still be mixed up, and the distance limits only suit this camera. In version 2, linking slightly lowered colour matches, from 32 to 30 of 40. It's still on because it hasn't been tested with version 3's one-frame requests.

Sightings are linked into visits by object type, main colour and place. A match **doesn't prove identity**. The system doesn't use face or number-plate recognition. If matching subjects appear together, or the colour is unknown, the visit is marked uncertain.

Someone or something is **confirmed absent** after at least **3 frames and 10 seconds** in a row without it, with the place observed throughout. The 10 seconds help stop a short run of missed detections from creating an extra visit. Coverage gaps restart this check. So does a matching subject whose zone is unknown.

Loitering is tracked by zone. Vehicle visits are counted **across the whole site**, because one trip can cross several zones. Absence from the site is only confirmed when every zone is observed. The simulated drone view never sees every zone at once, so **it can't confirm that a vehicle left the site**. Returns after a gap are only possible visits.

## 4. Alert rules

Settings are in `config/rules.yaml`.

| Rule | Confirmed | Possible |
|---|---|---|
| **Loitering:** 120 s, or 60 s from 22:00 to 06:00 | Observed time reaches the limit, with no uncertain link | First-to-last-sighting time reaches the limit, but the evidence has gaps or an uncertain link |
| **Frequency:** 3 visits in 24 hours | Confirmed visits reach the limit, with no uncertain link | The total reaches the limit only by including returns after gaps, or there's an uncertain link |

- **Observed time** only includes time between sightings up to 5 seconds apart, with no coverage gap.
- **Night limit:** the limit at the latest sighting applies, so it can change during a visit.
- **Possible visits aren't a maximum.** A gap can hide a whole visit.
- **The limit of 3 is a demo setting**, chosen after reviewing both videos. It isn't an independently tested limit.
- **Person down:** one valid detection raises a critical alert marked "Unverified: check now". It still works if the zone is unknown, the image is marked unusable or the frame arrives late. It doesn't contact emergency services.
- **Duplicates:** new evidence updates the existing alert. A possible alert can become confirmed, but a confirmed alert isn't downgraded.

"Confirmed" means **the evidence meets the rule**. It doesn't mean suspicious behaviour, and the model may still be wrong.

## 5. Storage

| Store | Holds | Why |
|---|---|---|
| **SQLite** | Frames, coverage, detections, visits, alerts and evidence links. Approval decisions too. | Linked records, exact filters and counts, and all-or-nothing updates |
| **Weaviate Cloud** | One collection with descriptions, text vectors and details such as time and zone | Search by meaning and keyword |
| **Local files** | Frames and saved model output | Kept out of Git |

- **Full record:** SQLite. The Weaviate index can be rebuilt from SQLite.
- **What's indexed:** successfully analysed frames. If a description and its details repeat, it's indexed once every 10 seconds. SQLite still has every frame. Meaning search **never triggers alerts**, and always returns the closest frames, even if none is a real match.
- **Weaviate limits:** the free plan allows 100,000 objects and one collection. At one frame per second, the fixed view of both videos is about 1,666 frames. Adding the drone view would double that.
- **Exact searches:** requests such as "show all truck events" use SQLite filters, because similarity search can miss results.
- **Updates:** each frame and its changes are saved together. Duplicate frame IDs are ignored. After a restart, the code replays saved frames to rebuild its state. Late frames are saved and can raise person-down alerts, but don't change visits.

For production, we'd consider PostgreSQL, object storage for images and a queue for several workers.

## 6. Agent

This LangGraph diagram was generated from the code using `get_graph().draw_mermaid()`. Solid arrows always run. Dotted arrows depend on the result.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	model(model)
	tools(tools)
	verify(verify)
	approve(approve)
	record(record)
	finish(finish)
	fallback(fallback)
	__end__([<p>__end__</p>]):::last
	__start__ --> model;
	approve --> record;
	model -.-> fallback;
	model -.-> tools;
	model -.-> verify;
	record --> finish;
	tools -.-> fallback;
	tools -.-> model;
	verify -.-> approve;
	verify -.-> fallback;
	verify -.-> finish;
	verify -.-> model;
	fallback --> __end__;
	finish --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Step | What it does |
|---|---|
| `model` | Asks Qwen to call tools or submit an answer |
| `tools` | Runs the read-only tools and saves the frame IDs they return |
| `verify` | Checks the answer, its sources and any suggested action. It can ask for a correction |
| `approve` | Uses `interrupt()` to pause until a person approves or rejects the action |
| `record` | Saves the decision once, using a unique ID. Actions are simulated |
| `finish` | Returns the answer and any action result |
| `fallback` | Returns no conclusion if the model fails, reaches its call limit or uses up its retries. It shows any frames found by the tools |

- **One agent:** every question uses the same evidence, so more agents would add delay without a separate job.
- **Tools:** these use fixed, read-only queries for events, frames, coverage, visits, alerts, patrol totals, objects and the timeline. The model can't write SQL. Text found in frames is treated as data.
- **Source check:** this confirms that cited frames came from this turn's tools. It **doesn't prove** they support the answer.
- **Approval:** LangGraph reruns an interrupted step when it resumes. The separate `record` step saves the decision with a unique ID, so it can't be recorded twice.
- **Context:** SQLite holds the evidence. `get_timeline` splits the whole patrol into at most 12 equal parts. Each part has sightings, activities, alerts, coverage and up to two example frames, so its size stays limited on long patrols. `list_objects` uses every saved sighting. LangGraph saves each chat, and older turns are cut down to the question and answer. The agent must look up evidence again for each question.
- **Video summary:** Qwen gets the timeline and object list, and must write one sentence. Code checks the sentence count and that every number appears in the facts. It asks again once if needed, then uses a code-written summary. These checks **don't prove that the summary is right**.

## 7. Models

| Job | Choice | Why |
|---|---|---|
| Frame analysis, agent and summaries | **Qwen3.5-9B** on RunPod | RunPod lists it as a vision and language model and offers a ready-made vLLM worker |
| Meaning search | **snowflake-arctic-embed-l-v2.0** on Weaviate Cloud | Turns descriptions and searches into text vectors |
| Coverage, visits and alerts | **Python code** | Repeatable and easy to test |

**CLIP, BLIP or a larger vision model?** CLIP matches images with text but doesn't write descriptions. BLIP can write captions. This project also needs a position for each subject and a set output format, so we chose Qwen. We didn't test CLIP or BLIP. CLIP ViT-B/32 uses 224×224 images, so it may miss small details.

We didn't test a larger Qwen model because of the deadline. Setup steps are in [runpod-setup.md](runpod-setup.md).

## 8. Streamlit app

- Frame search by time, object, colour, zone and words in the description, or by meaning with Weaviate
- **Hide images** switch, on by default
- Alerts with their reasons and evidence frames
- Coverage timeline that clearly shows gaps
- Event log with repeated sightings grouped, and a list of objects seen
- Agent chat, one-sentence video summary, timeline and simulated action approvals
- Clear Simulated, Recorded and Live labels

If no rule is triggered, the app says **"No alerts"** and shows which zones and times were observed.

## 9. Failures, privacy and security

| Problem | Response |
|---|---|
| Invalid output or a failed model request | Ask once more, then mark the frames as failed and their visible zones as `unusable`. The API client may also retry connection errors. |
| Wrong API key or endpoint | Stop the run instead of marking every frame as failed |
| First model request fails | Stop before replacing earlier results |
| Bad telemetry | Mark every zone `unknown`, but still check for person down |
| Saving fails | Undo that frame's changes, rebuild the state and allow a retry |

- **Keys:** stored in `.env`, which Git ignores.
- **Data sent out:** live mode sends video frames to RunPod. Weaviate receives descriptions and details, then makes the text vectors. It gets **no images**.
- **VIRAT:** footage and frames stay out of Git because the dataset's terms limit sharing. Accepting the terms doesn't give permission to share footage with people who haven't accepted them.
- **Privacy:** the prompt tells the model not to identify people, read number plates, or guess intent, age, gender or ethnicity.
- **Access:** the prototype has no login, so don't make it public.

## 10. Tests and experiments

Run the tests with `uv run pytest`. They cover:
- alert limits, midnight and the 24-hour window
- coverage gaps, missed detections, similar people and movement between zones
- person-down alerts, including missing telemetry and late frames
- restarts, duplicate frames and failed saves
- video sampling, model output checks and saved output

Experiments:
1. **Coverage on or off:** finished with 10 simulated cases. `Tracker(coverage_aware=False)` is the version without coverage.
2. **Scale:** finished with 86,400 simulated frames. Model speed isn't included.
3. **Agent:** two tests with real Qwen on one simulated scenario. The latest fixes weren't tested with real Qwen.
4. **Vision:** versions 1 and 2 ran on the same 60 frames. Eight of them were labelled before the first results were viewed. A person reviewed all eight later. Version 3 wasn't tested.
5. **Not done:** fixed view compared with the simulated drone view, and a test on separate video.

Text scenarios test the **logic**, not the vision model.

## 11. Project layout

```text
src/drone_analyst/
  models.py       shared data types
  config.py       loads and checks settings
  coverage.py     viewpoint matching and coverage
  tracking.py     sightings and visits
  rules.py        alert rules
  linking.py      keeps colours consistent using positions
  storage.py      SQLite records and queries
  search.py       Weaviate search
  pipeline.py     processes one frame at a time
  telemetry.py    simulated telemetry and patrol route
  text_parser.py  reads text frames
  scenario.py     loads text scenarios
  video.py        samples and crops video
  vlm.py          Qwen client, output checks and saved output
  reporting.py    event log, object list, timeline, coverage periods and patrol totals
  agent.py        LangGraph agent, approvals and summaries
  app.py          Streamlit app
  cli.py          commands
config/           site and alert settings
scenarios/        text scenarios and expected alerts
tests/            automated tests
docs/             design and setup guides
```

## 12. Assumptions and limits

- **Frequency threshold breach** means too many visits within a rolling time window.
- VIRAT is **fixed-camera footage, not drone footage**. Drone telemetry and the drone view are simulated.
- One frame per second can miss short events.
- Type and colour are weak ways to match subjects. If the model changes its mind about a colour, one person may look like two. Different people with the same colour top may also be linked if they're never seen together.
- A run of missed detections lasting at least 10 seconds can still create an extra visit.
- Coverage tracking shows gaps. It can't show what happened during them.
