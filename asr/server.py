#!/usr/bin/env python3
import http.server
import socketserver
import os
import sys
from pathlib import Path

PORT = 8000
DIRECTORY = "asr/data"

class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        # Enable CORS to allow browser access
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

        # Set appropriate content type based on file path
        path = self.path
        if path.endswith('.html') or path == '/':
            self.send_header('Content-Type', 'text/html; charset=utf-8')
        elif path.endswith('.txt'):
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
        elif path.endswith('.css'):
            self.send_header('Content-Type', 'text/css; charset=utf-8')
        elif path.endswith('.js'):
            self.send_header('Content-Type', 'application/javascript; charset=utf-8')

        super().end_headers()

if __name__ == "__main__":
    # Check if the directory exists
    if not Path(DIRECTORY).exists():
        print(f"Error: Directory '{DIRECTORY}' does not exist.")
        sys.exit(1)


    with socketserver.TCPServer(("", PORT), CustomHTTPRequestHandler) as httpd:
        print(f"Serving directory '{DIRECTORY}' at http://localhost:{PORT}")
        print("Server started - handle requests manually")
        print("Press Ctrl+C to stop the server")
        try:
            # Handle one request at a time instead of serve_forever
            while True:
                httpd.handle_request()
        except KeyboardInterrupt:
            print("\nServer stopped.")