#!/usr/bin/env python3
import subprocess
import sys
import os

# Change to project directory
os.chdir(r"c:\Users\user\Videos\FINAL YEAR PROJECT\uctp_solver")

# First, ensure python-docx is installed
print("Checking for python-docx...")
result = subprocess.run([sys.executable, "-m", "pip", "install", "python-docx", "-q"], 
                       capture_output=True, text=True)
if result.returncode == 0:
    print("✓ python-docx ready")
else:
    print("Note: pip install completed with:", result.stderr[:100])

# Now run the actual creation script
exec(open('create_chapters.py').read())
