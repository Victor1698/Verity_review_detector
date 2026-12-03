"""Compatibility entry point for the original report command."""
import sys
from run import main

if __name__ == "__main__":
    main(["all", *sys.argv[1:]])

