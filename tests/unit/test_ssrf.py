"""SSRF 防护校验单元测试。"""

import pytest

from app.core.ssrf import SsrfBlockedError, validate_url_sync


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "ftp://example.com/a",
        "file:///etc/passwd",
        "http://localhost:8080/internal",
        "http://127.0.0.1:8080/api",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/secret",
        "http://172.16.0.1/admin",
        "http://192.168.1.100/",
        "http://0.0.0.0:8000/",
        "http://[::1]:8080/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://service.local/api",
    ],
)
def test_ssrf_blocks_forbidden_targets(bad_url):
    with pytest.raises(SsrfBlockedError):
        validate_url_sync(bad_url)


def test_ssrf_allows_public_ip():
    assert validate_url_sync("https://8.8.8.8/dns-query") == "https://8.8.8.8/dns-query"


def test_ssrf_blocks_domain_resolving_to_private_ip(monkeypatch):
    def fake_getaddrinfo(host, port, type=0):
        return [(2, 1, 6, "", ("192.168.1.50", port))]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    with pytest.raises(SsrfBlockedError, match="受限内网 IP"):
        validate_url_sync("https://evil-rebind.example.com/hook")


def test_ssrf_allows_domain_resolving_to_public_ip(monkeypatch):
    def fake_getaddrinfo(host, port, type=0):
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    assert validate_url_sync("https://example.com/mcp") == "https://example.com/mcp"
