"""Run Part 3: reconstruction bottleneck with training-time Gaussian noise."""
import sys
from run_experiments import main

if __name__ == "__main__":
    sys.argv.extend(["--parts", "part3"])
    main()
