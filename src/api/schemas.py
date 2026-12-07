"""Public request and response contracts for the local HTTP service."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Payload(BaseModel):
    """Reject misspelled request fields."""

    model_config = ConfigDict(extra="forbid")


Identifier = Annotated[str, StringConstraints(min_length=1, max_length=1024)]
Weight = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class SongText(Payload):
    content: str = Field(max_length=1_048_576)
    file_type: Literal["txt", "csv"] = "txt"
    confirmations: dict[int, Identifier] = Field(default_factory=dict, max_length=500)


class ProfileRequest(Payload):
    favorite_track_ids: list[Identifier] = Field(min_length=1, max_length=20000)


class RecommendationRequest(ProfileRequest):
    blocked_artist_ids: list[Identifier] = Field(default_factory=list, max_length=20000)
    discovery_weight: Weight | None = None
    diversity_weight: Weight | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)


class Track(BaseModel):
    track_id: str
    track_title: str
    artist_id: str
    artist_name: str


class CatalogSource(BaseModel):
    """A configured inference catalog and the state of its local model."""

    id: Literal["combined"]
    label: str
    ready: bool
    tracks: int
    detail: str | None


class CatalogSources(BaseModel):
    sources: list[CatalogSource]


class Candidate(Track):
    score: float


class MatchedSong(BaseModel):
    line: int
    artist: str
    title: str
    status: Literal[
        "exact", "confirmed_exact", "confirmed_fuzzy", "manual", "uncertain", "unmatched"
    ]
    selected: Track | None
    candidates: list[Candidate]


class MatchSummary(BaseModel):
    total: int
    valid_unique: int
    invalid: int
    duplicates: int
    confirmed: int
    exact: int
    confirmed_exact: int
    confirmed_fuzzy: int
    manual: int
    uncertain: int
    unmatched: int
    match_rate: float | None
    exact_rate: float | None
    confirmed_fuzzy_rate: float | None
    unmatched_rate: float | None


class MatchReport(BaseModel):
    summary: MatchSummary
    matches: list[MatchedSong]
    invalid_lines: list[int]
    duplicate_lines: list[int]


class Recommendation(Track):
    rank: int
    relevance_score: float
    normalized_relevance: float
    novelty_score: float
    final_score: float
    artist_listener_count: int
    diversity_penalty: float
    explanation: str


class Rating(Payload):
    item_id: Identifier
    heard: bool = Field(strict=True)
    liking: int = Field(strict=True, ge=1, le=5)
    save: bool = Field(strict=True)


class Ballot(Payload):
    token: Identifier
    ratings: list[Rating] = Field(min_length=1, max_length=20)


class BlindItem(BaseModel):
    item_id: str
    track_title: str
    artist_name: str


class BlindSession(BaseModel):
    token: str
    items: list[BlindItem]
