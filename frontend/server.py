#!/usr/bin/env python3
"""
Simple HTTP server with no-cache headers for development.
This prevents browser caching of JavaScript files during development.
"""

import http.server
import socketserver
from functools import partial

class NoCacheHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler that adds no-cache headers to prevent browser caching."""

    def end_headers(self):
        # Add no-cache headers for all responses
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()

    def log_message(self, format, *args):
        # Suppress log messages for cleaner output
        pass

if __name__ == '__main__':
    PORT = 8080

    with socketserver.TCPServer(("", PORT), NoCacheHTTPRequestHandler) as httpd:
        print(f"Frontend server running at http://localhost:{PORT}")
        print(f"Open http://localhost:{PORT}/public/index.html")
        print("Press Ctrl+C to stop")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down...")
