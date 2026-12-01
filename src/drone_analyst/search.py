"""Weaviate frame search. SQLite is the full record, so this index can be rebuilt.

Images are never uploaded. Weaviate makes a text vector from each description.
"""

from __future__ import annotations

import os
from contextlib import AbstractContextManager
from datetime import datetime

import weaviate
from dotenv import load_dotenv
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter, MetadataQuery
from weaviate.util import generate_uuid5

from .config import ROOT
from .storage import Store

COLLECTION = "PatrolFrame"
REPEAT_SECONDS = 10


def frames_to_index(store: Store, stream_id: str) -> list[dict]:
    """Skip repeats of a description for up to 10 seconds. This saves embedding requests.

    Every frame is still in SQLite, where time and object searches check them all.
    """
    chosen: list[dict] = []
    for item in store.frames_for_replay(stream_id):
        description = item.analysis.description
        if not description or item.analysis.status != "ok":
            continue  # a failed analysis isn't evidence of anything
        detections = item.analysis.detections
        entry = {
            "frame_id": item.frame.id,
            "stream_id": stream_id,
            "captured_at": item.frame.captured_at,
            "description": description,
            "kinds": sorted({str(d.kind) for d in detections}),
            "colors": sorted({str(d.color) for d in detections}),
            "zones": sorted({d.zone for d in detections if d.zone}),
        }
        if chosen:
            last = chosen[-1]
            same = all(last[k] == entry[k] for k in ("description", "kinds", "colors", "zones"))
            gap = (entry["captured_at"] - last["captured_at"]).total_seconds()
            if same and gap < REPEAT_SECONDS:
                continue
        chosen.append(entry)
    return chosen


def connect() -> AbstractContextManager[weaviate.WeaviateClient]:
    load_dotenv(ROOT / ".env")
    missing = [n for n in ("WEAVIATE_URL", "WEAVIATE_API_KEY") if not os.getenv(n)]
    if missing:
        raise RuntimeError(f"add these to .env: {', '.join(missing)}")
    return weaviate.connect_to_weaviate_cloud(
        cluster_url=os.environ["WEAVIATE_URL"],
        auth_credentials=Auth.api_key(os.environ["WEAVIATE_API_KEY"]),
    )


class FrameIndex:
    def __init__(self, client: weaviate.WeaviateClient):
        self.client = client

    def create(self) -> None:
        """Create the collection if it's missing. Never replace an existing one."""
        if self.client.collections.exists(COLLECTION):
            return

        def exact(name: str, data_type: DataType = DataType.TEXT) -> Property:
            return Property(name=name, data_type=data_type, tokenization=Tokenization.FIELD)

        self.client.collections.create(
            COLLECTION,
            properties=[
                exact("frame_id"),
                exact("stream_id"),
                Property(name="captured_at", data_type=DataType.DATE),
                Property(name="description", data_type=DataType.TEXT),
                exact("kinds", DataType.TEXT_ARRAY),
                exact("colors", DataType.TEXT_ARRAY),
                exact("zones", DataType.TEXT_ARRAY),
            ],
            vector_config=[
                Configure.Vectors.text2vec_weaviate(
                    name="text", source_properties=["description"]
                ),
            ],
        )

    def index_stream(self, store: Store, stream_id: str) -> int:
        """Replace one stream's entries, and leave the others alone."""
        entries = frames_to_index(store, stream_id)
        self.create()
        frames = self.client.collections.get(COLLECTION)
        frames.data.delete_many(where=Filter.by_property("stream_id").equal(stream_id))
        with frames.batch.fixed_size(batch_size=50) as batch:
            for entry in entries:
                batch.add_object(
                    properties=entry,
                    uuid=generate_uuid5(entry["frame_id"]),
                )
        if frames.batch.failed_objects:
            failed = frames.batch.failed_objects
            raise RuntimeError(
                f"{len(failed)} of {len(entries)} frames weren't indexed: {failed[0].message}"
            )
        return len(entries)

    @staticmethod
    def _filter(stream_id: str, start: datetime | None, end: datetime | None):
        where = Filter.by_property("stream_id").equal(stream_id)
        if start:
            where = where & Filter.by_property("captured_at").greater_or_equal(start)
        if end:
            where = where & Filter.by_property("captured_at").less_or_equal(end)
        return where

    @staticmethod
    def _results(response, score: str) -> list[dict]:
        return [
            {
                "frame_id": item.properties["frame_id"],
                "description": item.properties["description"],
                score: getattr(item.metadata, score),
            }
            for item in response.objects
        ]

    def search_text(
        self,
        stream_id: str,
        query: str,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 12,
    ) -> list[dict]:
        """Search descriptions by meaning and keyword. A score isn't a probability."""
        response = self.client.collections.get(COLLECTION).query.hybrid(
            query=query,
            target_vector="text",
            alpha=0.6,  # slightly favours meaning over keywords; not tuned
            filters=self._filter(stream_id, start, end),
            limit=limit,
            return_metadata=MetadataQuery(score=True),
        )
        return self._results(response, "score")
