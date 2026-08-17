"""Run Part 2: bottleneck classification with CLS reconstruction."""
import sys
from run_experiments import main

if __name__ == "__main__":
    sys.argv.extend(["--parts", "part2"])
    main()
