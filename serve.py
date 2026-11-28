"""Optional local web server. Double-clicking index.html also works offline."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from functools import partial
if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    print('Open http://localhost:8000. Press Ctrl+C to stop.')
    ThreadingHTTPServer(('127.0.0.1',8000),partial(SimpleHTTPRequestHandler,directory=str(root))).serve_forever()
