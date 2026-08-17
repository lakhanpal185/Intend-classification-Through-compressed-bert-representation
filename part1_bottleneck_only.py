"""Run Part 1: classification with a bottleneck and no reconstruction."""
import sys
from run_experiments import main

if __name__ == "__main__":
    sys.argv.extend(["--parts", "part1"])
    main()
