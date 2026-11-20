"""Entry point.  mpirun -np 4 python main.py --github-user <handle> [--mode auto|gpu|cpu]"""
import sys
from hybrid_mpi_cuda_cache import main

if __name__ == "__main__":
    sys.exit(main())
