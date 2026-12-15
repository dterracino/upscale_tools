"""Exercise the attachment destination policy without external requests."""

import importlib.util
import ipaddress
import unittest
from unittest.mock import AsyncMock, patch

if importlib.util.find_spec('mcp') is None:
    raise unittest.SkipTest('Install the mcp extra to run MCP tests.')

import httpx2

from upscale_tools.mcp_service.jobs import JobError
from upscale_tools.mcp_service.public_download import _public, download_attachment


class Peer:
    def __init__(self, address: str):
        self.address = address

    def get_extra_info(self, info: str):
        return (self.address, 443) if info == 'server_addr' else None


class PublicDownloadTests(unittest.IsolatedAsyncioTestCase):
    def test_special_addresses_are_blocked(self):
        for host in ('127.0.0.1', '10.0.0.1', '169.254.169.254', '100.64.0.1', '192.0.2.1',
                     '198.18.0.1', '224.0.0.1', '240.0.0.1', '::1', 'fc00::1', 'fe80::1',
                     'ff02::1', '::ffff:127.0.0.1', '64:ff9b::7f00:1', '2002:7f00:1::1', '3fff::1'):
            with self.subTest(host=host):
                self.assertFalse(_public(ipaddress.ip_address(host)))
        self.assertTrue(_public(ipaddress.ip_address('1.1.1.1')))
        self.assertTrue(_public(ipaddress.ip_address('2606:4700::1')))

    async def test_invalid_urls_and_mixed_dns_fail_before_connect(self):
        with patch('upscale_tools.mcp_service.public_download.httpx2.AsyncClient') as client:
            for url in ('http://example.com/x', 'https://user:pass@example.com/x', 'https://example.com:8443/x',
                        'https://[fe80::1%25Ethernet]/x'):
                with self.subTest(url=url), self.assertRaisesRegex(JobError, 'HTTPS attachment URL'):
                    await download_attachment(url, bytearray().extend, None)
            records = tuple(map(ipaddress.ip_address, ('1.1.1.1', '127.0.0.1')))
            with patch('upscale_tools.mcp_service.public_download._resolve', new=AsyncMock(return_value=records)):
                with self.assertRaisesRegex(JobError, 'only to public'):
                    await download_attachment('https://example.com/x', bytearray().extend, None)
            client.assert_not_called()

    async def test_public_download_pins_ip_and_retains_tls_name_and_query(self):
        for address in ('1.1.1.1', '2606:4700::1'):
            records = (ipaddress.ip_address(address),)
            requests = []

            def respond(request):
                requests.append(request)
                return httpx2.Response(200, stream=httpx2.ByteStream(b'image'),
                                       extensions={'network_stream': Peer(address)})

            create_client = httpx2.AsyncClient
            with (patch('upscale_tools.mcp_service.public_download._resolve', new=AsyncMock(return_value=records)) as dns,
                  patch('upscale_tools.mcp_service.public_download.httpx2.AsyncClient',
                        side_effect=lambda **kwargs: create_client(transport=httpx2.MockTransport(respond), **kwargs)) as client):
                result = bytearray()
                await download_attachment('https://example.com/path?sig=token%2Fone', result.extend, None)
                self.assertEqual(result, b'image')
                dns.assert_awaited_once_with('example.com')
                self.assertEqual(len(requests), 1)
                request = requests[0]
                self.assertEqual(request.url.host, address)
                self.assertEqual(request.url.raw_path, b'/path?sig=token%2Fone')
                self.assertEqual(request.headers['Host'], 'example.com')
                self.assertEqual(request.extensions['sni_hostname'], 'example.com')
                self.assertFalse(client.call_args.kwargs['trust_env'])

    async def test_redirect_and_mismatched_peer_are_rejected_without_writing(self):
        for status, peer, message in ((302, '1.1.1.1', 'Could not download'), (200, '8.8.8.8', 'unexpected network')):
            requests = []

            def respond(request):
                requests.append(request)
                return httpx2.Response(status, headers={'Location': 'https://127.0.0.1/'},
                                       stream=httpx2.ByteStream(b'image'), extensions={'network_stream': Peer(peer)})

            create_client = httpx2.AsyncClient
            records = (ipaddress.ip_address('1.1.1.1'),)
            with (patch('upscale_tools.mcp_service.public_download._resolve', new=AsyncMock(return_value=records)),
                  patch('upscale_tools.mcp_service.public_download.httpx2.AsyncClient',
                        side_effect=lambda **kwargs: create_client(transport=httpx2.MockTransport(respond), **kwargs))):
                result = bytearray()
                with self.assertRaisesRegex(JobError, message):
                    await download_attachment('https://example.com/x', result.extend, None)
                self.assertEqual(result, b'')
                self.assertEqual(len(requests), 1)
