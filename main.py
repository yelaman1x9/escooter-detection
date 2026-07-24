"""Run the e-scooter detection webapp.

    uv run main.py        # then open http://127.0.0.1:8000

HOST and PORT can be overridden via the environment. The Docker image sets
HOST=0.0.0.0 so the server is reachable from outside the container.
"""

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "app.server:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
