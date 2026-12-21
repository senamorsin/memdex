"""Optional additional round on a separate local URL."""

import uvicorn

from experiments.quality.context import SECOND
from experiments.quality_rating import (
    DATABASE,
    IMAGES,
    create_app,
    questionnaire_permits,
)

if __name__ == "__main__":
    uvicorn.run(
        create_app(SECOND, IMAGES, DATABASE, screening=questionnaire_permits()),
        host="127.0.0.1",
        port=8734,
        access_log=False,
        proxy_headers=False,
    )
