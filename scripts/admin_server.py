"""Serve the local backstage admin JSON API."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from live_caught.admin import AdminError, dispatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--port', type=int, default=5181)
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            try:
                # BaseHTTPRequestHandler decodes the request line as ISO-8859-1.
                request_path = self.path.encode('latin1').decode('utf-8')
                url = urlsplit(request_path)
                length = int(self.headers.get('Content-Length', '0'))
                if length < 0 or length > 10_000_000:
                    raise AdminError(413, {'error': 'Request body too large'})
                data = json.loads(self.rfile.read(length)) if length else {}
                if not isinstance(data, dict):
                    raise AdminError(400, {'error': 'Request must be an object'})
                query = {key: values[0] for key, values in parse_qs(url.query).items()}
                result = dispatch(args.root, self.command, url.path, data, query.get('q', ''), query)
                if isinstance(result, Path):
                    return self.send_media(result)
                status = 200
            except ConnectionError:  # the player drops a request whenever it seeks
                return
            except AdminError as exc:
                status, result = exc.status, exc.payload
            except (ValueError, TypeError, AttributeError) as exc:
                status, result = 400, {'error': str(exc)}
            except FileNotFoundError as exc:
                status, result = 404, {'error': str(exc)}
            except Exception:
                import traceback
                traceback.print_exc()
                status, result = 500, {'error': 'Internal server error; see server log'}
            raw = isinstance(result, bytes)
            body = result if raw else json.dumps(result, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/octet-stream' if raw else 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_media(self, path):
            """Byte ranges, without which a browser cannot seek."""
            size = path.stat().st_size
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
            start, end = 0, size - 1
            if match and match[1]:
                start, end = int(match[1]), min(int(match[2] or end), end)
            elif match and match[2]:
                start = max(0, size - int(match[2]))
            if start > end:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            self.send_response(206 if match else 200)
            self.send_header('Content-Type', 'video/mp4' if path.suffix == '.mp4' else 'audio/ogg')
            self.send_header('Accept-Ranges', 'bytes')
            if match:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Content-Length', str(end - start + 1))
            self.end_headers()
            with path.open('rb') as f:
                f.seek(start)
                left = end - start + 1
                while left and (chunk := f.read(min(left, 1 << 18))):
                    self.wfile.write(chunk)
                    left -= len(chunk)

        do_GET = do_POST = do_PATCH = do_PUT = handle_request

    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == '__main__':
    main()
