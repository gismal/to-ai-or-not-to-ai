"""
The rate limiter (slowapi) and the one place that decides who the caller is

Why True-Client-IP: docs/ENGINEERING-DECISIONS.md#the-rate-limit-anyone-could-walk-around
"""

from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.requests import Request

MAX_IP_LENGTH = 45  # the longest IPv6 text form. Anything longer this isn't an address


def client_ip(request: Request) -> str:
    """
    The caller's real IP address, as used by every rate limit.

    On Render, X-Forwarded-For can't be trusted: Render's proxy only appends to it, so its
    first entry is whatever the client wrote. True-Client-IP can: Cloudflare sits in front
    of the app and overwrites it with the address it actually saw.
    Without the header (local runs, tests) the socket address is used.
    """
    forwarded = request.headers.get("true-client-ip", "").strip()
    if forwarded and len(forwarded) <= MAX_IP_LENGTH:
        return forwarded
    return get_remote_address(request)


# per-route limits like 5/secs on /predict keyed by the real client IP
limiter = Limiter(key_func=client_ip)
