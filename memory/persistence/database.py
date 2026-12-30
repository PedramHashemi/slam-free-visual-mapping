import os

from sqlalchemy import create_engine


def database():
    url = os.getenv("MAPPING_DATABASE_URL",
                    "postgresql+psycopg://mapping:local-dev-only@127.0.0.1:55432/mapping")
    return create_engine(url, hide_parameters=True)
