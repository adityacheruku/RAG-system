"""Bounded public HTTP fetching; never rely on DNS validation alone."""
import http.client
import ipaddress
import queue
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

MAX_BYTES = 1_000_000
MAX_REDIRECTS = 3
TOTAL_SECONDS = 12
CONNECT_SECONDS = 3
READ_SECONDS = 4
_dns_slots = threading.BoundedSemaphore(4)


class FetchError(Exception):
    pass


class UnsafeURL(FetchError):
    pass


def _public_address(address):
    try:
        ip = ipaddress.ip_address(address)
        return (ip.is_global and not ip.is_multicast and not ip.is_reserved
                and not ip.is_unspecified and not ip.is_loopback
                and not ip.is_link_local and not (ip.version == 6 and ip.ipv4_mapped))
    except ValueError:
        return False


def resolve_public(host, port, timeout=3):
    """Resolve with a bounded number of daemon workers and reject mixed answers."""
    if not _dns_slots.acquire(blocking=False):
        raise FetchError('DNS capacity exhausted')
    result = queue.Queue(maxsize=1)
    def lookup():
        try:
            result.put((True, socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
        except Exception:
            result.put((False, None))
        finally:
            _dns_slots.release()
    try:
        threading.Thread(target=lookup, daemon=True).start()
    except Exception:
        _dns_slots.release()
        raise FetchError('DNS worker unavailable') from None
    try:
        ok, records = result.get(timeout=timeout)
    except queue.Empty as exc:
        raise FetchError('DNS timeout') from exc
    if not ok or not records:
        raise FetchError('DNS failed')
    addresses = list(dict.fromkeys(record[4][0] for record in records))
    if not addresses or not all(_public_address(address) for address in addresses):
        raise UnsafeURL('Non-public address')
    return addresses


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, address, hostname, port, timeout):
        super().__init__(hostname, port, timeout=timeout, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        raw = socket.create_connection((self.address, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise


def open_connection(scheme, address, hostname, port, timeout):
    if scheme == 'https':
        return _PinnedHTTPS(address, hostname, port, timeout)
    return http.client.HTTPConnection(address, port, timeout=timeout)


@dataclass(frozen=True)
class FetchedPage:
    body: bytes
    final_url: str


def fetch(url):
    return _fetch(url).body


def fetch_page(url, deadline=None):
    """Research path: preserve final URL and enforce a shared deadline."""
    return _fetch(url, deadline=deadline, strict=True)


def _fetch(url, deadline=None, strict=False):
    """Fetch a small public page; redirects are independently revalidated."""
    local_deadline = time.monotonic() + TOTAL_SECONDS
    deadline = min(local_deadline, deadline) if deadline is not None else local_deadline
    for hop in range(MAX_REDIRECTS + 1):
        try:
            if not isinstance(url, str) or len(url) > 4096 or any(ord(c) < 32 for c in url):
                raise UnsafeURL('Invalid URL')
            parts = urlsplit(url)
            host = parts.hostname
            if parts.scheme.lower() not in ('http', 'https') or not host or parts.username is not None or parts.password is not None:
                raise UnsafeURL('Invalid URL')
            if '%' in host:
                raise UnsafeURL('Invalid hostname')
            try:
                literal = ipaddress.ip_address(host)
            except ValueError:
                literal = None
            if literal is not None and not _public_address(host):
                raise UnsafeURL('Non-public address')
            scheme = parts.scheme.lower()
            port = parts.port if parts.port is not None else (443 if scheme == 'https' else 80)
            if strict and port != (443 if scheme == 'https' else 80):
                raise UnsafeURL('Nonstandard port')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FetchError('Deadline exceeded')
            addresses = resolve_public(host, port, min(3, remaining))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise FetchError('Deadline exceeded')
            # DNS result is never looked up again by the HTTP connection.
            conn = open_connection(scheme, addresses[0], host, port, min(CONNECT_SECONDS, remaining))
            active_socket = [None]
            def abort():
                sock = active_socket[0] or getattr(conn, 'sock', None)
                if sock:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            timer = threading.Timer(max(0, deadline - time.monotonic()), abort)
            timer.daemon = True
            timer.start()
            try:
                host_header = f'[{host}]' if ':' in host else host
                if port != (443 if scheme == 'https' else 80):
                    host_header += f':{port}'
                path = parts.path or '/'
                if parts.query:
                    path += '?' + parts.query
                conn.request('GET', path, headers={'Host': host_header, 'Accept-Encoding': 'identity', 'Connection': 'close'})
                active_socket[0] = conn.sock
                response = conn.getresponse()
                if response.status in (301, 302, 303, 307, 308):
                    location = response.getheader('Location')
                    if hop >= MAX_REDIRECTS or not location:
                        raise FetchError('Redirect limit')
                    next_url = urljoin(url, location)
                    if strict and scheme == 'https' and urlsplit(next_url).scheme.lower() != 'https':
                        raise UnsafeURL('HTTPS downgrade')
                    url = next_url
                    continue
                if response.status != 200:
                    raise FetchError('Unsuccessful response')
                if strict:
                    media_type = (response.getheader('Content-Type') or '').split(';', 1)[0].strip().lower()
                    if media_type not in ('text/html', 'application/xhtml+xml'):
                        raise FetchError('Unsupported content type')
                encoding = response.getheader('Content-Encoding')
                if encoding and encoding.lower().strip() != 'identity':
                    raise FetchError('Compressed response not accepted')
                length = response.getheader('Content-Length')
                if length is not None and (not length.isdecimal() or int(length) > MAX_BYTES):
                    raise FetchError('Response too large')
                chunks = []
                size = 0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise FetchError('Deadline exceeded')
                    if conn.sock:
                        conn.sock.settimeout(min(READ_SECONDS, remaining))
                    chunk = response.read1(min(16384, MAX_BYTES + 1 - size))
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise FetchError('Response too large')
                    chunks.append(chunk)
                return FetchedPage(b''.join(chunks), url)
            finally:
                timer.cancel()
                conn.close()
        except FetchError:
            raise
        except (OSError, ValueError, http.client.HTTPException, TimeoutError) as exc:
            raise FetchError('Fetch failed') from exc
    raise FetchError('Redirect limit')
