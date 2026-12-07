"""Bounded, reconnecting MJPEG transport shared by the PC relay and S100."""
from collections import deque
from dataclasses import dataclass
import http.client
import re
import ssl
import threading
import time
from urllib.parse import urlsplit

MAX_JPEG = 8 * 1024 * 1024


def iter_jpegs(response):
    content_type = response.getheader('Content-Type', '')
    match = re.search(r'boundary="?([^;"\s]+)', content_type, re.I)
    if 'multipart/' not in content_type.lower() or not match:
        raise ValueError('Expected a multipart MJPEG stream')
    boundary = b'--' + match.group(1).encode('ascii')
    preamble = 0
    while True:
        line = response.readline(8193)
        if not line:
            raise EOFError('MJPEG connection closed')
        preamble += len(line)
        if len(line) > 8192 or preamble > 65536:
            raise ValueError('Invalid multipart boundary')
        line = line.strip()
        if line == boundary + b'--':
            return
        if line != boundary:
            continue
        preamble = 0
        headers = {}
        header_bytes = 0
        while True:
            line = response.readline(8193)
            header_bytes += len(line)
            if not line or len(line) > 8192 or header_bytes > 32768:
                raise ValueError('Invalid MJPEG part headers')
            if not line.strip():
                break
            name, separator, value = line.partition(b':')
            if not separator:
                raise ValueError('Invalid MJPEG header')
            headers[name.decode('ascii').lower()] = value.decode('latin1').strip()
        length = int(headers.get('content-length', '0'))
        if not 4 <= length <= MAX_JPEG:
            raise ValueError('Missing or excessive JPEG Content-Length')
        data = bytearray()
        while len(data) < length:
            chunk = response.read(length - len(data))
            if not chunk:
                raise EOFError('Truncated JPEG')
            data.extend(chunk)
        jpeg = bytes(data)
        if not jpeg.startswith(b'\xff\xd8') or not jpeg.endswith(b'\xff\xd9'):
            raise ValueError('Invalid JPEG markers')
        yield jpeg, headers


@dataclass(frozen=True)
class Frame:
    jpeg: bytes
    sequence: int
    generation: int
    received: float
    headers: dict


class LatestJpegStream:
    def __init__(self, url, stale_seconds=1.5, timeout=4, verify_tls=True):
        self.url = url
        self.stale_seconds = stale_seconds
        self.timeout = timeout
        self.verify_tls = verify_tls
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.frame = None
        self.sequence = 0
        self.generation = 0
        self.error = 'Waiting for video'
        self.times = deque(maxlen=60)
        self._connection = None
        self.thread = threading.Thread(target=self._run, daemon=True, name='latest-mjpeg')

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        while not self.stop.is_set():
            connection = None
            try:
                parts = urlsplit(self.url)
                if parts.scheme not in ('http', 'https') or not parts.hostname:
                    raise ValueError('Video URL must be HTTP or HTTPS')
                kwargs = {'timeout': self.timeout}
                cls = http.client.HTTPConnection
                if parts.scheme == 'https':
                    cls = http.client.HTTPSConnection
                    kwargs['context'] = (ssl.create_default_context() if self.verify_tls
                                         else ssl._create_unverified_context())
                connection = cls(parts.hostname, parts.port, **kwargs)
                self._connection = connection
                path = parts.path or '/'
                if parts.query:
                    path += '?' + parts.query
                connection.request('GET', path, headers={'Accept': 'multipart/x-mixed-replace'})
                response = connection.getresponse()
                if response.status != 200:
                    raise ConnectionError('Video HTTP ' + str(response.status))
                with self.condition:
                    self.generation += 1
                    self.frame = None
                    self.times.clear()
                previous = None
                for jpeg, headers in iter_jpegs(response):
                    if self.stop.is_set():
                        break
                    # Repeated cached JPEGs must not keep an old pose alive.
                    if jpeg == previous:
                        continue
                    previous = jpeg
                    now = time.monotonic()
                    with self.condition:
                        self.sequence += 1
                        self.frame = Frame(jpeg, self.sequence, self.generation, now, headers)
                        self.times.append(now)
                        self.error = None
                        self.condition.notify_all()
                if not self.stop.is_set():
                    raise EOFError('Video ended')
            except Exception as exc:
                with self.condition:
                    self.error = str(exc)
                    self.frame = None
                    self.condition.notify_all()
            finally:
                if connection is not None:
                    connection.close()
                self._connection = None
            self.stop.wait(1)

    def snapshot(self):
        with self.condition:
            frame = self.frame
            if frame is None or time.monotonic() - frame.received > self.stale_seconds:
                return None
            return frame

    def next_frame(self, after=-1, timeout=1):
        deadline = time.monotonic() + timeout
        with self.condition:
            while not self.stop.is_set():
                frame = self.snapshot()
                if frame is not None and frame.sequence != after:
                    return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.condition.wait(remaining)
        return None

    def status(self):
        with self.condition:
            frame = self.frame
            age = time.monotonic() - frame.received if frame else None
            fps = ((len(self.times) - 1) / (self.times[-1] - self.times[0])
                   if len(self.times) > 1 and self.times[-1] > self.times[0] else 0)
            ready = frame is not None and age <= self.stale_seconds
            return {'ready': ready, 'url': self.url, 'frames': self.sequence,
                    'connections': self.generation, 'fps': round(fps, 2),
                    'age_ms': round(age * 1000, 1) if age is not None else None,
                    'error': None if ready else self.error or 'Video frame is stale'}

    def close(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        connection = self._connection
        if connection is not None:
            connection.close()
        self.thread.join(timeout=self.timeout + 1)


def write_part(handler, frame):
    origin = frame.headers.get('x-source-generation', str(frame.generation))
    generation = str(frame.generation) + ':' + origin
    # Only relay locally generated ASCII metadata, not arbitrary upstream headers.
    generation = re.sub(r'[^0-9:]', '', generation)[:100]
    age_ms = max(0, round((time.monotonic() - frame.received) * 1000))
    header = ('--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(frame.jpeg))
              + '\r\nX-Frame-Sequence: ' + str(frame.sequence)
              + '\r\nX-Source-Generation: ' + generation
              + '\r\nX-Relay-Age-Ms: ' + str(age_ms) + '\r\n\r\n')
    handler.wfile.write(header.encode('ascii') + frame.jpeg + b'\r\n')
    handler.wfile.flush()


def serve_mjpeg(handler, stream, stop):
    handler.connection.settimeout(5)
    handler.send_response(200)
    handler.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
    handler.send_header('Cache-Control', 'no-store')
    handler.end_headers()
    sequence = -1
    while not stop.is_set():
        frame = stream.next_frame(sequence, timeout=1)
        if frame is not None:
            sequence = frame.sequence
            write_part(handler, frame)
