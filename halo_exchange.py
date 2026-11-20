"""Non-blocking MPI halo exchange over contiguous 1-D buffers (host or pinned memory)."""
import numpy as np
from mpi4py import MPI
from config import TAG_TO_UP, TAG_TO_DOWN, TAG_TO_LEFT, TAG_TO_RIGHT


class HaloExchanger:
    """Buffers: send_{top,bottom} (nx), send_{left,right} (ny); recv_* likewise.

    Direction convention: my top row travels UP (tag TO_UP) and is received by my up-neighbour
    into ITS bottom ghost row, i.e. I receive from DOWN with tag TO_UP into recv_bottom, etc.
    Missing neighbours are MPI.PROC_NULL: their recv buffers stay zero (Dirichlet boundary)."""

    def __init__(self, cart_comm, neighbors, ny, nx, alloc):
        self.comm, self.nb = cart_comm, neighbors
        mk = lambda n: alloc(n, dtype=np.float64) if alloc is not np.zeros else np.zeros(n)
        self.send_top, self.send_bottom = mk(nx), mk(nx)
        self.send_left, self.send_right = mk(ny), mk(ny)
        self.recv_top, self.recv_bottom = mk(nx), mk(nx)
        self.recv_left, self.recv_right = mk(ny), mk(ny)
        for b in (self.recv_top, self.recv_bottom, self.recv_left, self.recv_right):
            b[:] = 0.0
        self.reqs = []

    def post_recvs(self):
        c, nb = self.comm, self.nb
        self.reqs = [
            c.Irecv(self.recv_top, source=nb["up"], tag=TAG_TO_DOWN),
            c.Irecv(self.recv_bottom, source=nb["down"], tag=TAG_TO_UP),
            c.Irecv(self.recv_left, source=nb["left"], tag=TAG_TO_RIGHT),
            c.Irecv(self.recv_right, source=nb["right"], tag=TAG_TO_LEFT),
        ]

    def post_sends(self):
        c, nb = self.comm, self.nb
        self.reqs += [
            c.Isend(self.send_top, dest=nb["up"], tag=TAG_TO_UP),
            c.Isend(self.send_bottom, dest=nb["down"], tag=TAG_TO_DOWN),
            c.Isend(self.send_left, dest=nb["left"], tag=TAG_TO_LEFT),
            c.Isend(self.send_right, dest=nb["right"], tag=TAG_TO_RIGHT),
        ]

    def wait(self):
        MPI.Request.Waitall(self.reqs)
        self.reqs = []


def pack_halos_cpu(u, ex, ny, nx):
    ex.send_top[:] = u[1, 1:nx + 1]
    ex.send_bottom[:] = u[ny, 1:nx + 1]
    ex.send_left[:] = u[1:ny + 1, 1]       # strided column -> contiguous buffer
    ex.send_right[:] = u[1:ny + 1, nx]


def unpack_halos_cpu(u, ex, ny, nx):
    u[0, 1:nx + 1] = ex.recv_top
    u[ny + 1, 1:nx + 1] = ex.recv_bottom
    u[1:ny + 1, 0] = ex.recv_left
    u[1:ny + 1, nx + 1] = ex.recv_right
