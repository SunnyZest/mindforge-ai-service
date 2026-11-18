"""SSRF（服务端请求伪造）防护工具。

用于校验管理员配置的自定义 HTTP 工具 URL 或外部 MCP Server 地址：
- 仅允许 http / https 协议；
- 解析域名对应的全部 IP，拦截回环、内网私有网段、链路本地（云元数据 169.254.169.254）、
  未指定地址（0.0.0.0）与组播/保留地址。
"""

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse


class SsrfBlockedError(ValueError):
    """目标 URL 触发 SSRF 安全拦截。"""


_ALLOWED_SCHEMES = {"http", "https"}
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "metadata.google.internal"}


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True

    # IPv4 映射的 IPv6 地址（如 ::ffff:127.0.0.1）先还原成 IPv4 再判断
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_url_sync(url: str) -> str:
    """同步校验 URL 是否安全（含 DNS 解析检查）。返回清洗后的 URL。"""
    cleaned = (url or "").strip()
    if not cleaned:
        raise SsrfBlockedError("目标 URL 不能为空")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise SsrfBlockedError(f"不支持的协议：{scheme or '(空)'}，仅允许 http / https")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise SsrfBlockedError("URL 缺少主机名")

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise SsrfBlockedError(f"禁止访问内网或本地主机：{hostname}")

    # 如果本身就是字面 IP，直接校验
    try:
        ipaddress.ip_address(hostname)
        if _is_forbidden_ip(hostname):
            raise SsrfBlockedError(f"禁止访问内网或保留 IP：{hostname}")
        return cleaned
    except ValueError:
        pass

    # 域名解析：确保所有解析出的 A / AAAA 记录均为公网合法 IP
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SsrfBlockedError(f"域名解析失败（{hostname}）：{exc}") from exc

    if not addr_infos:
        raise SsrfBlockedError(f"域名无可用解析记录：{hostname}")

    for info in addr_infos:
        ip_str = str(info[4][0])
        if _is_forbidden_ip(ip_str):
            raise SsrfBlockedError(f"域名 {hostname} 解析到受限内网 IP（{ip_str}），已拒绝访问")

    return cleaned


async def validate_url(url: str) -> str:
    """异步校验 URL 安全性（DNS 解析放到线程池避免阻塞事件循环）。"""
    return await asyncio.to_thread(validate_url_sync, url)
