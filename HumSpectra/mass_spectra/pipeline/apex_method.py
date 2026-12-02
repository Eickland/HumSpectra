"""Чтение параметров Apex-метода (.d/*.m/apexAcquisition.method)."""
from __future__ import annotations

import glob
import os
import re
from typing import Dict, Optional


def method_path(d_path: str) -> Optional[str]:
    ms = sorted(glob.glob(os.path.join(d_path, "*.m", "apexAcquisition.method")))
    return ms[0] if ms else None


def read_apex_method(d_path: str) -> Dict[str, object]:
    """NS, NS_status, полярность, ML1–ML3, дата и имя метода."""
    p = method_path(d_path)
    if not p:
        return {}
    text = open(p, encoding="utf-8", errors="ignore").read()
    params = dict(re.findall(
        r"<param><name>([^<]+)</name><value>([^<]*)</value></param>", text))
    out: Dict[str, object] = {
        "method": os.path.basename(os.path.dirname(p)),
        "NS": _num(params.get("NS")),
        "NS_status": _num(params.get("NS_status")),
        "Polarity": params.get("Polarity"),
        "ML1": _num(params.get("ML1")),
        "ML2": _num(params.get("ML2")),
        "ML3": _num(params.get("ML3")),
    }
    m = re.search(r"<date>([A-Za-z]{3})_(\d{1,2})_(\d{4})", text)
    if m:
        months = {v: i for i, v in enumerate(
            ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}
        out["date"] = f"{int(m.group(3)):04d}-{months.get(m.group(1), 0):02d}-{int(m.group(2)):02d}"
    else:
        out["date"] = None
    return out


def _num(v):
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except ValueError:
        return None
