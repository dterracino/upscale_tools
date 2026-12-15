"""Stream an HTTPS attachment through a validated, pinned public endpoint."""

import asyncio
import ipaddress
import logging
import socket
from collections.abc import Callable
from concurrent.futures import Future
from threading import BoundedSemaphore, Thread
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

import httpx2

from .jobs import JobError

_LOG = logging.getLogger(__name__)
_DNS_SLOTS = BoundedSemaphore(4)
_IPV4_SPECIAL = tuple(map(ipaddress.IPv4Network, ('192.0.0.0/24', '192.88.99.0/24')))
_IPV6_UNICAST = ipaddress.IPv6Network('2000::/3')
_IPV6_SPECIAL = tuple(map(ipaddress.IPv6Network, ('2001::/23', '2001:db8::/32', '2002::/16', '3fff::/20')))

type _IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


@runtime_checkable
class _NetworkStream(Protocol):
    def get_extra_info(self, info: str) -> object: ...


def _public(address: _IPAddress) -> bool:
    if not address.is_global or address.is_multicast or address.is_reserved:
        return False
    if isinstance(address, ipaddress.IPv4Address):
        return not any(address in network for network in _IPV4_SPECIAL)
    return address.scope_id is None and address in _IPV6_UNICAST and not any(
        address in network for network in _IPV6_SPECIAL
    )


async def _resolve(host: str) -> tuple[_IPAddress, ...]:
    if not _DNS_SLOTS.acquire(blocking=False):
        raise JobError('attachment_unavailable', 'Attachment DNS lookups are busy. Retry shortly.')
    resolved: Future[tuple[_IPAddress, ...]] = Future()

    def lookup() -> None:
        try:
            if resolved.set_running_or_notify_cancel():
                records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
                resolved.set_result(tuple(dict.fromkeys(ipaddress.ip_address(row[4][0]) for row in records)))
        except (OSError, ValueError) as error:
            resolved.set_exception(error)
        finally:
            _DNS_SLOTS.release()

    # A stuck OS resolver cannot delay request cancellation or prevent the MCP process from exiting.
    try:
        Thread(target=lookup, name='attachment-dns', daemon=True).start()
    except RuntimeError:
        _DNS_SLOTS.release()
        raise
    return await asyncio.wrap_future(resolved)


def _https_url(value: str) -> httpx2.URL:
    try:
        parsed = urlsplit(value)
        if (parsed.scheme == 'https' and parsed.hostname and parsed.username is None
                and parsed.port in (None, 443) and '%' not in parsed.hostname
                and '\\' not in value and not any(ord(char) <= 32 or ord(char) == 127 for char in value)):
            return httpx2.URL(value)
    except (ValueError, httpx2.InvalidURL):
        pass
    raise JobError('attachment_origin', 'Use an HTTPS attachment URL on port 443 without embedded credentials.')


def _verify_peer(response: httpx2.Response, pinned: _IPAddress) -> None:
    stream: object = response.extensions.get('network_stream')
    peer = stream.get_extra_info('server_addr') if isinstance(stream, _NetworkStream) else None
    match peer:
        case (str(address), 443) | (str(address), 443, int(), 0) if ipaddress.ip_address(address) == pinned:
            return
        case _:
            raise JobError('attachment_origin', 'The attachment connected to an unexpected network destination.')


async def download_attachment(url: str, write: Callable[[bytes], None], origins: tuple[str, ...] | None) -> None:
    """Send verified bytes to the caller, with an optional additional exact origin allowlist."""
    target = _https_url(url)
    host = target.raw_host.decode('ascii')
    authority = f'[{host}]' if ':' in host else host
    _LOG.info('Observed attachment hostname: %s', authority)
    if origins is not None and f'https://{authority}' not in origins:
        raise JobError('attachment_origin', f'The attachment must come from a configured image source. Attachment hostname: {host}.')
    try:
        async with asyncio.timeout(20):
            addresses = await _resolve(host)
            if not addresses or any(not _public(address) for address in addresses):
                raise JobError('attachment_origin', 'The attachment hostname must resolve only to public IP addresses.')
            for address in addresses:
                # Use a fresh pool for each pinned address and TLS hostname. No proxy or redirect may replace the destination.
                async with httpx2.AsyncClient(follow_redirects=False, trust_env=False, timeout=5) as client:
                    try:
                        async with client.stream(
                            'GET', target.copy_with(host=str(address)), headers={'Host': authority, 'Accept-Encoding': 'identity'},
                            extensions={'sni_hostname': host},
                        ) as response:
                            _verify_peer(response, address)
                            response.raise_for_status()
                            async for chunk in response.aiter_raw(chunk_size=64 * 1024):
                                write(chunk)
                            return
                    except (httpx2.ConnectError, httpx2.ConnectTimeout):
                        if address == addresses[-1]:
                            raise
    except (TimeoutError, httpx2.TimeoutException):
        raise JobError('attachment_timeout', 'The attachment download exceeded its time budget.') from None
    except (OSError, ValueError, httpx2.HTTPError):
        raise JobError('attachment_unavailable', 'Could not download the attachment. Reattach the image and retry.') from None
