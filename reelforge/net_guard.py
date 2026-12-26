"""Unified outbound network guard: SSRF, cloud metadata, DNS rebinding, and redirect defense.

Stdlib only so `doctor` and all backends can share one validated HTTP/HTTPS connection path.
Every `connect()` resolves DNS via `socket.getaddrinfo`, validates every resolved IP before dialing,
and connects directly to the validated IP (preventing DNS rebinding TOCTOU).
"""
from __future__ import annotations

import http.client
import ipaddress
import socket
import urllib.parse
import urllib.request

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_CGNAT = ipaddress.ip_network("100.64.0.0/10")


class SSRFError(OSError):
    """Blocked outbound network destination."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so bearer tokens or media are never forwarded to another host."""

    def redirect_request(self, *a):
        return None


def is_local_host(host: str) -> bool:
    """Explicit loopback hostname whitelist only."""
    return (host or "").strip().lower().strip("[]") in LOCAL_HOSTS


def is_local(url: str) -> bool:
    """True when URL points to localhost or a loopback/unspecified IP."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def validate_ip(ip_str: str, *, allow_local: bool = False) -> None:
    """Validate a resolved IP address against SSRF, cloud metadata, and private-network rules."""
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    # Unconditionally blocked even when allow_local=True
    if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        raise SSRFError(f"blocked restricted IP {ip}")
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT:
        raise SSRFError(f"blocked CGNAT IP {ip}")
    if allow_local:
        if ip.is_loopback:
            return
        raise SSRFError(f"local host resolved to non-loopback IP {ip}")
    if ip.is_reserved or ip.is_private or ip.is_loopback or not ip.is_global:
        raise SSRFError(f"blocked non-global IP {ip}")


def _resolve_and_connect(host: str, port: int, timeout: float | None, source_address) -> socket.socket:
    allow_local = is_local_host(host)
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    if not infos:
        raise OSError(f"could not resolve {host}")
    for _, _, _, _, sa in infos:
        validate_ip(sa[0], allow_local=allow_local)
    last_err: OSError | None = None
    for af, socktype, proto, _, sa in infos:
        sock = None
        try:
            sock = socket.socket(af, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT and timeout is not None:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as e:
            last_err = e
            if sock is not None:
                sock.close()
    raise last_err or OSError(f"connection failed for {host}:{port}")


def _validate_host_ips(host: str, port: int, *, allow_local: bool) -> None:
    """Resolve and validate every IP of host against SSRF/metadata/private IP rules."""
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    if not infos:
        raise OSError(f"could not resolve {host}")
    for _, _, _, _, sa in infos:
        validate_ip(sa[0], allow_local=allow_local)


class SafeHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        if self._tunnel_host:
            _validate_host_ips(self._tunnel_host, self._tunnel_port or 80, allow_local=False)
        self.sock = _resolve_and_connect(self.host, self.port, self.timeout, self.source_address)
        if self._tunnel_host:
            self._tunnel()


class SafeHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        if self._tunnel_host:
            _validate_host_ips(self._tunnel_host, self._tunnel_port or 443, allow_local=False)
        sock = _resolve_and_connect(self.host, self.port, self.timeout, self.source_address)
        if self._tunnel_host:
            self.sock = sock
            self._tunnel()
            server_hostname = self._tunnel_host
        else:
            server_hostname = self.host
        self.sock = self._context.wrap_socket(sock, server_hostname=server_hostname)


class SafeHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(SafeHTTPConnection, req)


class SafeHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(SafeHTTPSConnection, req, context=self._context)


def safe_opener(*extra_handlers, ignore_proxy: bool = False) -> urllib.request.OpenerDirector:
    """Build a urllib opener with SSRF-guarded HTTP/HTTPS handlers and redirects disabled."""
    handlers = [urllib.request.ProxyHandler({})] if ignore_proxy else []
    handlers.extend((SafeHTTPHandler(), SafeHTTPSHandler(), NoRedirect(), *extra_handlers))
    return urllib.request.build_opener(*handlers)


build_safe_opener = safe_opener


def urlopen_safe(url_or_req: str | urllib.request.Request, *, timeout: float = 60.0):
    """Open an HTTP/HTTPS URL or Request through the SSRF-guarded, no-redirect opener."""
    return safe_opener().open(url_or_req, timeout=timeout)
