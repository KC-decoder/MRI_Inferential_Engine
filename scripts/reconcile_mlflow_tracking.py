#!/usr/bin/env python
"""Retry MLflow evidence publication for one completed inference job."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.common import db
from services.common.tracking_reconciliation import reconcile_tracking


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--job-id",
        required=True,
        help="Completed inference job to reconcile",
    )
    args = parser.parse_args()

    connection = db.connect()

    try:
        receipt = reconcile_tracking(connection, args.job_id)
    except (KeyError, ValueError) as exc:
        print(
            json.dumps(
                {
                    "status": "invalid",
                    "error": str(exc),
                }
            )
        )
        return 2
    finally:
        connection.close()

    print(json.dumps(receipt, indent=2))
    return 0 if receipt.get("status") == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
