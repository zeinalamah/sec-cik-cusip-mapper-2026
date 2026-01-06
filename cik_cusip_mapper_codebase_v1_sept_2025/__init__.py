"""Top‑level package for the CUSIP–CIK mapping project.

This file makes the project a proper Python package and also provides
compatibility shims.  Historically the package was called
``cik_cusip_mapper_new`` and some external tools still refer to it by
that name.  When the package directory is renamed (for example, to
``cik_cusip_mapper_new_updated``) attempts to import
``cik_cusip_mapper_new`` would normally fail.  To preserve backwards
compatibility we alias the current package into ``sys.modules`` under
the canonical name on import.  This ensures that statements like
``import cik_cusip_mapper_new.config`` resolve correctly regardless of
the actual on‑disk directory name.

No executable logic lives here; see :mod:`pipeline` or :mod:`cli` for
the primary entry points.
"""

from __future__ import annotations

import sys

# Expose the package under the canonical name ``cik_cusip_mapper_new``.
# If this module's name differs from the canonical name, register
# ourselves under the expected key in sys.modules.  This allows
# ``import cik_cusip_mapper_new.config`` to succeed even when the
# containing directory has been renamed.  Without this alias the
# import in ``cli.py`` when executed as a script would raise
# ``ModuleNotFoundError``.
current_name = __name__
canonical_name = "cik_cusip_mapper_new"
if current_name != canonical_name:
    sys.modules[canonical_name] = sys.modules[current_name]

__all__: list[str] = []