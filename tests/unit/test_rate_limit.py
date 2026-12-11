"""
This unit test modules is testing the rate limiting functionality of the API.
It ensures that the defined rate limits are correctly enforces for both demo and real API keys and the unauthorized access is properly handled
"""

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from src.api.rate_limits import demo_limit
from src.config import settings


def _client(scope: str, limit: int, behind_proxy: bool = False) -> TestClient:
    """
    Setting up a FastAPI test client with a single route that is protected by the demo_limit dependency

    behind_proxy=True adds the same proxy-header layer production runs (uvicorn with
    --forwarded-allow-ips='*'), which copies X-Forwarded-For into the socket address
    """
    app = FastAPI()

    @app.get("/x", dependencies=[Depends(demo_limit(scope, limit))])
    def x():
        return {"ok": True}

    if behind_proxy:
        return TestClient(ProxyHeadersMiddleware(app, trusted_hosts="*"))
    return TestClient(app)


def test_demo_key_is_limited_per_window():
    """
    Testing the rate limiting for demo API keys.
    This test ensures that the defined rate limits are correctly enforced, allowing only a specified number of requests within a given time window.

    Assertions:
        - The first two requests return a 200 status code, indicating successful access.
        - The third request returns a 429 status code, indicating that the rate limit has been exceeded.
        - The response headers include a "retry-after" field, indicating when the client can
    """

    c = _client("t_limited", 2)
    h = {"X-API-Key": settings.DEMO_API_KEY}
    codes = [c.get("/x", headers=h).status_code for _ in range(3)]

    assert codes == [200, 200, 429]
    assert "retry-after" in c.get("/x", headers=h).headers


def test_real_key_is_not_limited():
    """
    Testing how users with real API keys are not subject to the same rate limiting as demo users.

    Args:
        scope (str): The scope of the API key (e.g., "t_real", "t_limited")

    Assertions:
        - All requests return a 200 status code, indicating successful access without any rate limiting.
    """
    c = _client("t_real", 2)
    h = {"X-API-Key": settings.API_KEY.get_secret_value()}
    assert all(c.get("/x", headers=h).status_code == 200 for _ in range(10))


def test_bad_key_is_rejected_before_counting():
    """
    Testing handling of unauthorized access attempts with invalid API keys.
    This test ensures that requests with invalid API keys are rejected before they are counted towards the rate limit.

    Assertions:
        - The response status code is 401 for unauthorized access.
    """

    c = _client("t_bad", 2)
    assert c.get("/x", headers={"X-API-Keys": "nope"}).status_code == 401


# -- Who is the caller? -----------------------------------------------------------
def _request(headers: dict[str, str], socket_ip: str = "10.0.0.1"):
    from starlette.requests import Request

    scope = {
        "type": "http",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": (socket_ip, 1234),
    }
    return Request(scope)


def test_client_ip_trusts_cloudflares_header():
    from src.infra.limiter import client_ip

    assert client_ip(_request({"True-Client-IP": "203.0.113.7"})) == "203.0.113.7"


def test_client_ip_ignores_a_spoofed_forwarded_for():
    """On Render, X-Forwarded-For starts with whatever the client wrote: never use it."""
    from src.infra.limiter import client_ip

    request = _request(
        {"X-Forwarded-For": "1.2.3.4, 203.0.113.7", "True-Client-IP": "203.0.113.7"}
    )
    assert client_ip(request) == "203.0.113.7"


def test_client_ip_falls_back_to_the_socket_locally():
    from src.infra.limiter import client_ip

    assert client_ip(_request({})) == "10.0.0.1"


def test_client_ip_rejects_junk_in_the_header():
    from src.infra.limiter import client_ip

    assert client_ip(_request({"True-Client-IP": "x" * 500})) == "10.0.0.1"


def test_fake_forwarded_for_does_not_reset_the_demo_budget():
    """
    The bypass found on production: a new fake X-Forwarded-For per request.

    Behind the proxy layer, as on Render: the client writes X-Forwarded-For, Cloudflare
    sets True-Client-IP to the real address.
    """
    c = _client("t_spoof", 2, behind_proxy=True)
    codes = [
        c.get(
            "/x",
            headers={
                "X-API-Key": settings.DEMO_API_KEY,
                "X-Forwarded-For": f"198.51.100.{i}",
                "True-Client-IP": "203.0.113.9",
            },
        ).status_code
        for i in range(3)
    ]
    assert codes == [200, 200, 429]


def test_each_real_client_gets_its_own_budget():
    c = _client("t_two_clients", 1)
    key = {"X-API-Key": settings.DEMO_API_KEY}
    first = c.get("/x", headers={**key, "True-Client-IP": "203.0.113.1"})
    second = c.get("/x", headers={**key, "True-Client-IP": "203.0.113.2"})
    assert first.status_code == second.status_code == 200
