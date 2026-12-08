from typing import Annotated

from pydantic import BaseModel, Field


class DetectionOut(BaseModel):
    box: Annotated[list[float], Field(min_length=4, max_length=4, description="[x1, y1, x2, y2] in pixels")]
    score: Annotated[float, Field(ge=0.0, le=1.0, description="Model Confidence")]


class PredictionResponse(BaseModel):
    detections: list[DetectionOut]
    count: int
    score_threshold: float
    image_width: int
    image_height: int
