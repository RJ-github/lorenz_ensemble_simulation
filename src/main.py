import numpy as np
from mpi4py import MPI
from observables import average_height


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Parameter space
rho_values = np.linspace(0.0, 100.0, 1000)

# Distribute parameters among processes
chunks = np.array_split(rho_values, size)
local_rho = chunks[rank]

# Warm up Numba before benchmarking
average_height(28.0, T=1.0, transient=0.0)

comm.Barrier()
start = MPI.Wtime()

# Compute local results
local_results = []

for rho in local_rho:

    z_avg = average_height(rho)

    local_results.append((rho, z_avg))

# Gather results on root process
results = comm.gather(local_results, root=0)

elapsed = MPI.Wtime() - start

runtime = comm.reduce(
    elapsed, op=MPI.MAX, root=0
)

if rank == 0:

    import matplotlib.pyplot as plt

    results = np.concatenate(results, axis=0)
    results = results[results[:, 0].argsort()]

    print(f"Processes: {size}")
    print(f"Runtime: {runtime:.4f} seconds")

    np.savetxt(
        "results.csv",
        results,
        delimiter=",",
        header="rho,average_height",
        comments=""
    )

    plt.plot(
        results[:, 0],
        results[:, 1]
    )

    plt.xlabel(r"$\rho$")
    plt.ylabel(r"$\overline{z}$")
    plt.title("Lorenz System Average Height")
    plt.grid(alpha=0.2)
    plt.savefig("average_height.png", dpi=300)
