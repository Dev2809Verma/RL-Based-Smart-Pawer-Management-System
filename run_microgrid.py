"""
Launch script for the Smart Microgrid Interactive Virtual Environment.
Opens virtual_microgrid.html directly in the default web browser.
"""
import webbrowser
import os
import http.server
import socketserver
import sys

PORT = 8501

def main():
    file_path = os.path.abspath("virtual_microgrid.html")
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        sys.exit(1)
        
    print("=" * 60)
    print("  ⚡ Smart Microgrid Interactive Virtual Environment")
    print("=" * 60)
    print(f"Opening interactive dashboard at: file:///{file_path.replace(os.sep, '/')}")
    webbrowser.open(f"file:///{file_path.replace(os.sep, '/')}")
    print("Dashboard launched! You can interact directly in your browser.")

if __name__ == "__main__":
    main()
