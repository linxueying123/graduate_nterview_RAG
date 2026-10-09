"""Development entry point for the Graduate Interview RAG web application."""

from rag_app.api import create_app
from rag_app.core.config import Settings


settings = Settings.from_env()
app = create_app(settings)


if __name__ == '__main__':
    app.run(host=settings.host, port=settings.port, debug=False)
