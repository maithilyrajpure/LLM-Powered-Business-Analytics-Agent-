from logging.config import fileConfig
from sqlalchemy import engine_from_config, pool
from sqlalchemy.orm import DeclarativeBase
from alembic import context

# ── Load settings (config only — never import app.core.database here) ─────────
# database.py calls create_async_engine() at module level which crashes under
# Alembic (needs asyncpg driver, but Alembic uses psycopg2).
from app.core.config import settings

# ── Alembic config object must be assigned before set_main_option ──────────────
config = context.config

# Escape % in the URL (configparser treats % as interpolation syntax)
sync_url = settings.DATABASE_URL_SYNC.replace("%", "%%")
config.set_main_option("sqlalchemy.url", sync_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ── Build a standalone Base without touching the async engine ──────────────────
class Base(DeclarativeBase):
    pass

import app.core.database as _db_module
_db_module.Base = Base       # redirect model registrations to our local Base
import app.models.models     # noqa: F401 — populates Base.metadata

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()