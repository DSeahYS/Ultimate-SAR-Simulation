#!/usr/bin/env python3
from __future__ import annotations

import importlib.metadata as md
import re
import sys
from collections import deque

from packaging.requirements import Requirement

ALLOWED_SPDX = {
    "0BSD",
    "Apache-2.0",
    "BSD-1-Clause",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0",
    "HPND",
    "ISC",
    "MIT",
    "MIT-CMU",
    "MPL-2.0",
    "PSF-2.0",
    "Python-2.0",
    "Unlicense",
    "Zlib",
}

FORBIDDEN_RE = re.compile(
    r"\b(?:A?GPL(?:-[0-9.]+)?|LGPL(?:-[0-9.]+)?|SSPL|BUSL|"
    r"proprietary|non[- ]?commercial|all rights reserved|commercial license)\b",
    re.IGNORECASE,
)

CLASSIFIER_MAP = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: zlib/libpng License": "Zlib",
    "License :: OSI Approved :: Zero-Clause BSD (0BSD)": "0BSD",
    "License :: CC0 1.0 Universal (CC0 1.0) Public Domain Dedication": "CC0-1.0",
    "License :: OSI Approved :: The Unlicense (Unlicense)": "Unlicense",
}


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _collect_core_closure(root_pkg: str) -> list[md.Distribution]:
    seen: dict[str, md.Distribution] = {}
    queue: deque[str] = deque([root_pkg])
    while queue:
        name = queue.popleft()
        key = _normalize_name(name)
        if key in seen:
            continue
        dist = md.distribution(name)
        seen[key] = dist
        for req_str in dist.requires or []:
            req = Requirement(req_str)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            queue.append(req.name)
    return [seen[k] for k in sorted(seen) if k != _normalize_name(root_pkg)]


def _spdx_tokens(expr: str) -> list[str]:
    cleaned = re.sub(r"[()]", " ", expr)
    return [tok for tok in cleaned.split() if tok.upper() not in {"AND", "OR", "WITH"}]


def _classify_license(dist: md.Distribution) -> tuple[str, bool, str]:
    meta = dist.metadata
    expr = meta.get("License-Expression")
    lic_raw = meta.get("License") or ""
    classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]

    if expr:
        if FORBIDDEN_RE.search(expr):
            return expr, False, "forbidden license expression"
        tokens = _spdx_tokens(expr)
        if tokens and all(tok in ALLOWED_SPDX for tok in tokens):
            return expr, True, "ok"
        return expr, False, f"unapproved SPDX token(s): {tokens}"

    if classifiers:
        for clf in classifiers:
            if FORBIDDEN_RE.search(clf):
                return "; ".join(classifiers), False, "forbidden license classifier"
        mapped = [CLASSIFIER_MAP[c] for c in classifiers if c in CLASSIFIER_MAP]
        if len(mapped) == len(classifiers):
            return ", ".join(dict.fromkeys(mapped)), True, "ok"
        unmapped = [c for c in classifiers if c not in CLASSIFIER_MAP]
        return "; ".join(unmapped), False, "unapproved license classifier"

    if FORBIDDEN_RE.search(lic_raw):
        label = lic_raw.splitlines()[0].strip() if lic_raw.strip() else "UNKNOWN"
        return label, False, "forbidden license text"

    lic_first = lic_raw.splitlines()[0].strip() if lic_raw.strip() else ""
    if lic_first in ALLOWED_SPDX:
        return lic_first, True, "ok"

    return lic_first or "UNKNOWN", False, "missing or unrecognized license metadata"


def main() -> int:
    dists = _collect_core_closure("sarsim")
    failures: list[tuple[str, str, str, str]] = []
    print(f"{'PACKAGE':<24} {'VERSION':<16} {'LICENSE':<42} STATUS")
    print("-" * 92)
    for dist in dists:
        pkg_name = dist.metadata["Name"]
        lic_label, ok, reason = _classify_license(dist)
        status = "OK" if ok else f"FAIL ({reason})"
        print(f"{pkg_name:<24} {dist.version:<16} {lic_label:<42} {status}")
        if not ok:
            failures.append((pkg_name, dist.version, lic_label, reason))

    print("-" * 92)
    print(f"Checked {len(dists)} core runtime dependencies; {len(failures)} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
