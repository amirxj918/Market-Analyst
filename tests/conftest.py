"""Every test runs against a throwaway data folder, never your real settings."""
import os
import sys
import tempfile

os.environ["FA_HOME"] = tempfile.mkdtemp(prefix="fa-test-")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
