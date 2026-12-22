"""Reversible catalogue exclusions and local moderator administration.

python -m src.catalogue_admin grant --uid 42
python -m src.catalogue_admin revoke --username NAME --db PATH
"""

import argparse
import os
import time
import unicodedata
from pathlib import Path

from fastapi import APIRouter, Depends, Request

from src import accounts

router = APIRouter(prefix="/api/catalogue", dependencies=[Depends(accounts._private)])


def hidden(accounts, scope):
    with accounts.connection() as db:
        return {
            row["meme"]
            for row in db.execute(
                "SELECT meme FROM catalogue_hidden WHERE scope = ?", (scope,)
            )
        }


@router.delete("/{id}")
@router.put("/{id}")
def moderate(request: Request, id: str):
    actor = accounts.require_user(request)
    store = request.app.state.accounts
    engine = request.app.state.search
    scope = engine.meta["scope"]
    visibility = engine.visibility
    # Keep commit and publication ordered even for concurrent moderators.
    with visibility.lock:
        with store.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if not accounts.can_moderate(db, actor):
                raise accounts._error(403, "Требуются права модератора.")
            key = visibility.aliases.get(id, id)
            if key not in visibility.items:
                raise accounts._error(404, "Мем не найден.")
            if request.method == "DELETE":
                db.execute(
                    """INSERT INTO catalogue_hidden(scope, meme, hidden_at, actor)
                       VALUES (?, ?, ?, ?) ON CONFLICT(scope, meme) DO NOTHING""",
                    (scope, key, int(time.time()), actor),
                )
            else:
                # A formerly canonical ID can become an alias after reindexing.
                group = [key] + [k for k, v in visibility.aliases.items() if v == key]
                db.executemany(
                    "DELETE FROM catalogue_hidden WHERE scope = ? AND meme = ?",
                    ((scope, item) for item in group),
                )
        visibility.publish(hidden(store, scope))
    return {"ok": True, "id": key}


def set_role(store, enabled, *, uid=None, username=None):
    """Grant/revoke by immutable user ID. Never reserve a name for a future user."""
    if (uid is None) == (username is None):
        raise ValueError("Укажите либо идентификатор, либо имя пользователя.")
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        if username is not None:
            key = unicodedata.normalize("NFKC", username.strip()).casefold()
            user = db.execute(
                "SELECT id FROM users WHERE username_key = ?", (key,)
            ).fetchone()
        elif 1 <= uid < 2**63:
            user = db.execute("SELECT id FROM users WHERE id = ?", (uid,)).fetchone()
        else:
            raise ValueError("Некорректный идентификатор пользователя.")
        if user is None:
            raise ValueError("Пользователь не найден.")
        uid = user["id"]
        if enabled:
            db.execute(
                """INSERT INTO catalogue_moderators(user_id, granted_at) VALUES (?, ?)
                   ON CONFLICT(user_id) DO NOTHING""",
                (uid, int(time.time())),
            )
        else:
            db.execute("DELETE FROM catalogue_moderators WHERE user_id = ?", (uid,))
    return uid


def main(argv=None):
    parser = argparse.ArgumentParser(description="Права модератора каталога Memdex")
    parser.add_argument("action", choices=("grant", "revoke"))
    user = parser.add_mutually_exclusive_group(required=True)
    user.add_argument("--uid", type=int)
    user.add_argument("--username")
    parser.add_argument(
        "--db",
        type=Path,
        default=os.environ.get("MEMDEX_ACCOUNTS_DB") or accounts.DEFAULT_DB,
    )
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error("База аккаунтов не найдена.")
    enabled = args.action == "grant"
    try:
        uid = set_role(
            accounts.Accounts(args.db), enabled, uid=args.uid, username=args.username
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"uid={uid} can_moderate={enabled}")


if __name__ == "__main__":
    main()
