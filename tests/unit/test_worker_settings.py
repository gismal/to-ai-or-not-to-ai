"""How the worker reaches Redis: TLS must check who it's talking to."""

from src.worker.tasks import redis_settings


def test_a_tls_url_checks_the_certificate_and_the_hostname():
    """rediss:// is Upstash in production: an unchecked certificate would let anyone pose as Redis."""
    conf = redis_settings("rediss://default:secret@eu1-example.upstash.io:6380/0")
    assert conf.ssl is True
    assert conf.ssl_cert_reqs == "required"
    assert conf.ssl_check_hostname is True
    assert (conf.host, conf.port, conf.password) == (
        "eu1-example.upstash.io",
        6380,
        "secret",
    )


def test_a_plain_url_stays_plain():
    """Local Docker Redis (redis://) has no TLS to check."""
    conf = redis_settings("redis://redis:6379/0")
    assert conf.ssl is False
    assert (conf.host, conf.port, conf.database) == ("redis", 6379, 0)


def test_no_redis_gives_harmless_defaults():
    """REDIS_URL=none must not crash at import: the API imports these settings too."""
    conf = redis_settings("none")
    assert conf.ssl is False
