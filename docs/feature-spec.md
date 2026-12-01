# Feature spec

## Who it's for

A property owner or security operator who can't watch every drone patrol. It helps them **notice events sooner, check the evidence and see what the drone couldn't check**.

## Key requirements

1. **Alerts people can check:** raise loitering, repeat-visit and person-down alerts using set rules. Show the reason, strength of evidence and frames for each one.
2. **Clear coverage:** record whether each zone was observed in each frame. Failed analysis or missing telemetry never means "all clear".
3. **Searchable history and useful answers:** log each sighting and frame, and make them searchable. Summarise the video, answer follow-up questions using saved evidence, and suggest actions. **A person must approve each action.**

## Features

| Feature | How it works |
|---|---|
| Loitering alert | 120 seconds by day or 60 seconds from 22:00 to 06:00. Gaps and uncertain links can make an alert "possible" instead of "confirmed" |
| Repeat-visit alert | 3 matching vehicle visits across the whole site in 24 hours |
| Person-down alert | One valid observation raises a critical, unverified alert |
| Coverage timeline | Shows what was observed, unusable, unknown or not in view |
| Event log | Readable entries such as "Blue Ford F150 spotted at Car park (west), 10:00:00". Repeated sightings are grouped |
| Frame search | Exact filters in SQLite, plus meaning search in Weaviate |
| Analyst agent | Can list the objects seen and what happened across the whole patrol. Uses read-only tools, checks its sources and remembers the chat |
| Video summary | One sentence based on a timeline made by code. Code also checks its numbers |

## Not included

- face recognition, number-plate recognition or identifying people
- guessing someone's intent
- contacting guards or emergency services
- flying a real drone

## How we'll judge it

- Every scenario gives its expected result.
- Coverage tracking reduces false **confirmed** alerts and missed events in the coverage experiment. We also report any extra possible alerts.
- Vision results are compared with labels checked by a person. Report raw counts and the sample size.
