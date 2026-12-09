"""Clean the accounts before a demonstration: keep ONE administrator, delete every other account, create a field-agent account.

Nothing is changed unless you pass --yes: without it the script only shows what it would do.

Examples (from anywhere):
    python scripts/reset_accounts.py                                  # shows the plan, changes nothing
    python scripts/reset_accounts.py --yes --agent-name "Natacha" --agent-phone "034 12 345 67" \\
        --agent-username agent.sofia --agent-email agent.sofia@example.org
        # keeps 'admin', deletes the other accounts, creates the agent in Sofia and prints its password once

The agent is created APPROVED and ACTIVE in the region given by --region (default MDG-SOF, Sofia): its account and its profile are attached to
that region and it is listed in the Agents tab of that region. Approved agents of the deleted accounts stay as SMS contacts; add
--deactivate-other-agents so that only the new agent receives the SMS during the demonstration.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import string
import sys
from pathlib import Path

# Put the project root first on the import path (an unset PYTHONPATH, or another package called `src`), and run from the root so that .env is found.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.database import AsyncSessionLocal  # noqa: E402
from src.fieldops.account_reset import deactivate_other_agents, plan_reset, reset_accounts  # noqa: E402
from src.fieldops.agent_accounts import AccountError, create_agent_account  # noqa: E402
from src.fieldops.db import ensure_schema  # noqa: E402


def _password() -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(12))


async def main(args: argparse.Namespace) -> int:
    await ensure_schema()
    async with AsyncSessionLocal() as db:
        try:
            plan = await plan_reset(db, args.keep)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            return 1
        print(f"Kept account: {plan['keep']['username']} ({plan['keep']['role']})")
        print(f"Accounts to delete ({len(plan['delete'])}):")
        for u in plan["delete"]:
            print(f"  - {u['username']} ({u['role']}, region {u['region_id'] or '-'})")
        if plan["agents_kept_as_contacts"]:
            print(f"Agents who keep existing as SMS contacts, without sign-in ({len(plan['agents_kept_as_contacts'])}): " + ", ".join(a["full_name"] for a in plan["agents_kept_as_contacts"]))
        if plan["requests_deleted"]:
            print(f"Sign-up requests deleted with their account ({len(plan['requests_deleted'])}): " + ", ".join(a["full_name"] for a in plan["requests_deleted"]))
        wants_agent = bool(args.agent_name and args.agent_phone and args.agent_username and args.agent_email)
        print(f"Field agent to create in {args.region}: " + (f"{args.agent_name} ({args.agent_username})" if wants_agent else "none (give --agent-name, --agent-phone, --agent-username and --agent-email)"))
        if not args.yes:
            print("\nNothing was changed. Run again with --yes to apply.")
            return 0
        try:
            done = await reset_accounts(db, args.keep)
            created = None
            password = args.agent_password or _password()
            if wants_agent:
                created = await create_agent_account(db, full_name=args.agent_name, phone=args.agent_phone, username=args.agent_username, email=args.agent_email, password=password, region_id=args.region)
            muted = await deactivate_other_agents(db, created["agent_id"] if created else None) if args.deactivate_other_agents else 0
            await db.commit()
        except AccountError as exc:
            await db.rollback()
            print(f"ERROR: {exc.message} Nothing was changed.")
            return 1
        except Exception as exc:  # noqa: BLE001  e.g. another table that still refers to a deleted account
            await db.rollback()
            print(f"ERROR: {exc}\nNothing was changed.")
            return 1
    print(f"\nDone: {done['accounts_deleted']} account(s) deleted, {done['agents_unlinked']} agent(s) kept as contacts, {done['requests_deleted']} request(s) deleted.")
    if args.deactivate_other_agents:
        print(f"{muted} other agent contact(s) marked inactive: they no longer receive SMS.")
    if created:
        print(f"Agent created in {created['region_id']}: username {created['username']}, password {password}  (shown only once), phone {created['phone']}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", default="admin", help="username of the administrator to keep (default: admin)")
    parser.add_argument("--yes", action="store_true", help="apply the changes (without it, only the plan is shown)")
    parser.add_argument("--region", default="MDG-SOF", help="region of the new agent (default: MDG-SOF, Sofia)")
    parser.add_argument("--agent-name")
    parser.add_argument("--agent-phone")
    parser.add_argument("--agent-username")
    parser.add_argument("--agent-email")
    parser.add_argument("--agent-password", help="at least 8 characters; generated and printed if omitted")
    parser.add_argument("--deactivate-other-agents", action="store_true", help="mark every other agent contact inactive, so that only the new agent receives SMS")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
